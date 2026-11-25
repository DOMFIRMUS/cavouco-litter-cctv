"""Avalia os detectores treinados (Artigo 1).

Para cada experimento concluído em TRABALHO/treinos:

1. métricas do Ultralytics no subconjunto de teste da sua divisão
   (P, R, mAP50, mAP50-95 por classe e média) e na versão de classe única
   ("qualquer item de lixo", ``single_cls``);
2. revocação e precisão por faixa de tamanho (lado geométrico da caixa no
   quadro 1920x1080: < 32, 32–64, 64–128, > 128 px), com casamento por
   IoU >= 0,5 no limiar de confiança de operação (0,35);
3. o efeito do vazamento: o modelo treinado na divisão original do Roboflow
   (por quadro) no seu próprio teste, comparado ao modelo principal no teste
   por vídeo; e os dois modelos nas mesmas imagens, as de teste que as duas
   divisões compartilham (o modelo por quadro tem quase-duplicatas delas no
   treino; o principal nunca viu esses vídeos). O teste por vídeo inteiro não
   serve para o modelo por quadro: ~70 % dessas imagens estavam no treino dele.
4. o pré-treino externo incluiu imagens sintéticas do PROSHEA coladas sobre quadros desta câmera, e um dos fundos
   é de uma gravação do teste por vídeo (02d_conferir_sinteticos.py; 24 quadros, nenhum com item anotado). O
   modelo com pré-treino externo e o principal são avaliados também no teste sem os quadros dessas gravações.

Saídas: saidas/tabelas/deteccao_metricas.csv, deteccao_por_tamanho.csv e
saidas/deteccao_resumo.json.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, util  # noqa: E402

DATASET = config.TRABALHO / "dataset_proshea"
TREINOS = config.TRABALHO / "treinos"
SAIDAS = config.ARTIGO1 / "saidas"
CLASSES = ["non-plastic", "plastic", "unidentified"]
FAIXAS = [(0, 32), (32, 64), (64, 128), (128, 10_000)]
CONF_OPERACAO = 0.35
# gravações cujos quadros serviram de fundo às imagens sintéticas do pré-treino externo e que estão no teste por
# vídeo: lidas pela legenda (02d_conferir_sinteticos.py) e conferidas à vista nas imagens com dígitos encobertos
FUNDOS_SINTETICOS_NO_TESTE = {"20240622060000_20240622063000"}


def _iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(1e-9, aa[:, None] + ab[None, :] - inter)


def rotulos(lbl: Path, W=1920, H=1080) -> np.ndarray:
    if not lbl.exists():
        return np.zeros((0, 5))
    a = np.loadtxt(lbl, ndmin=2)
    if a.size == 0:
        return np.zeros((0, 5))
    c, x, y, w, h = a.T
    return np.stack([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H, c], 1)


def por_tamanho(modelo, pasta_teste: Path, imgsz: int, nome: str) -> list[dict]:
    """Revocação (agnóstica de classe) e precisão por faixa de tamanho."""
    imgs = sorted((pasta_teste / "images").glob("*.*"))
    gts, preds = [], []
    for i in range(0, len(imgs), 16):
        res = modelo.predict([str(p) for p in imgs[i:i + 16]], imgsz=imgsz, conf=CONF_OPERACAO, verbose=False,
                             device="cpu")
        for p, r in zip(imgs[i:i + 16], res):
            H0, W0 = r.orig_shape
            g = rotulos(pasta_teste / "labels" / (p.stem + ".txt"), W0, H0)
            # tamanho sempre na escala 1920x1080 (imagens não recuperadas estão em 640x640 esticado)
            g_tam = np.sqrt((g[:, 2] - g[:, 0]) * 1920 / W0 * (g[:, 3] - g[:, 1]) * 1080 / H0)
            d = r.boxes.xyxy.numpy() if len(r.boxes) else np.zeros((0, 4))
            d_tam = np.sqrt((d[:, 2] - d[:, 0]) * 1920 / W0 * (d[:, 3] - d[:, 1]) * 1080 / H0)
            gm = np.zeros(len(g), bool); dm = np.zeros(len(d), bool)
            if len(g) and len(d):
                I = _iou(g[:, :4], d)
                while True:
                    i_, j_ = np.unravel_index(np.argmax(I), I.shape)
                    if I[i_, j_] < 0.5:
                        break
                    gm[i_] = dm[j_] = True
                    I[i_, :] = -1; I[:, j_] = -1
            gts += list(zip(g_tam, gm)); preds += list(zip(d_tam, dm))
    gts = np.array(gts).reshape(-1, 2); preds = np.array(preds).reshape(-1, 2)
    out = []
    for lo, hi in FAIXAS:
        mg = (gts[:, 0] >= lo) & (gts[:, 0] < hi); mp = (preds[:, 0] >= lo) & (preds[:, 0] < hi)
        out.append({"modelo": nome, "faixa_px": f"{lo}-{hi if hi < 10_000 else 'inf'}", "n_gt": int(mg.sum()),
                    "revocacao": float(gts[mg, 1].mean()) if mg.any() else np.nan, "n_pred": int(mp.sum()),
                    "precisao": float(preds[mp, 1].mean()) if mp.any() else np.nan})
    return out


def validar(modelo, data_yaml: Path, imgsz: int, single_cls: bool):
    # workers=0: as fotos dos rios túrbidos têm 12000 x 5320 px (~190 MB decodificadas); vários processos de leitura
    # ao mesmo tempo, com os treinos ocupando a RAM, fizeram o OpenCV falhar ("Image Not Found", 03/11/2026).
    # Uma falha dessas é momentânea: tenta de novo depois de liberar memória.
    import gc
    import time
    for tentativa in range(3):
        try:
            r = modelo.val(data=str(data_yaml), split="test", imgsz=imgsz, batch=8, device="cpu", workers=0,
                           single_cls=single_cls, conf=0.001, iou=0.6, plots=False, verbose=False,
                           project=str(config.TRABALHO / "val_tmp"), name="v", exist_ok=True)
            break
        except (FileNotFoundError, OSError) as e:
            if tentativa == 2:
                raise
            print(f"[repete] {data_yaml.parent.name}: {e!r}"[:200], flush=True)
            gc.collect(); time.sleep(60)
    linhas = [{"classe": "todas", "P": r.box.mp, "R": r.box.mr, "mAP50": r.box.map50, "mAP50_95": r.box.map}]
    if not single_cls:
        for i, c in enumerate(r.box.ap_class_index):
            p, rr, ap50, ap = r.box.class_result(i)
            # nomes do próprio modelo: o pré-treino externo tem outras classes (lixo, vegetação)
            linhas.append({"classe": modelo.names.get(int(c), CLASSES[int(c)]) if isinstance(modelo.names, dict)
                           else CLASSES[int(c)], "P": p, "R": rr, "mAP50": ap50, "mAP50_95": ap})
    return linhas


def _copiar(origem: Path, destino: Path):
    """Cópia idempotente e com novas tentativas: no disco USB exFAT, sob carga, o Windows às vezes recusa a cópia
    ou até a consulta ao arquivo (WinError 1450, recursos insuficientes; ver cavouco.util.tentar)."""
    if util.existe(destino) and util.tentar(destino.stat).st_size == util.tentar(origem.stat).st_size:
        return
    util.tentar(shutil.copyfile, origem, destino, espera=2.0)


def teste_comum() -> Path:
    """Imagens de teste comuns às divisões por quadro e por vídeo (mesmos arquivos e rótulos), com data.yaml próprio."""
    dest = DATASET / "teste_comum_quadro_video"
    origem = DATASET / "por_video" / "test"
    comuns = sorted({p.name for p in (DATASET / "roboflow_por_quadro" / "test" / "images").iterdir()}
                    & {p.name for p in (origem / "images").iterdir()})
    for sub in ("images", "labels"):
        (dest / "test" / sub).mkdir(parents=True, exist_ok=True)
    for n in comuns:
        _copiar(origem / "images" / n, dest / "test" / "images" / n)
        lbl = origem / "labels" / (Path(n).stem + ".txt")
        if lbl.exists():
            _copiar(lbl, dest / "test" / "labels" / lbl.name)
    (dest / "data.yaml").write_text(f"train: test/images\nval: test/images\ntest: test/images\n"
                                    f"nc: 3\nnames: {CLASSES}\n", encoding="utf-8")   # relativo ao data.yaml
    return dest / "data.yaml"


def teste_sem_fundos() -> Path:
    """Teste por vídeo sem os quadros das gravações usadas como fundo das imagens sintéticas do pré-treino externo."""
    meta = pd.read_csv(config.DADOS / "anotacoes" / "proshea_metadados.csv")
    ids = meta.arquivo.astype(str).str.extract(r"(\d{14}_\d{14})")[0]
    fora = {Path(p).name for p in meta.img640[ids.isin(FUNDOS_SINTETICOS_NO_TESTE)]}
    dest = DATASET / "teste_por_video_sem_fundos"
    origem = DATASET / "por_video" / "test"
    for sub in ("images", "labels"):
        (dest / "test" / sub).mkdir(parents=True, exist_ok=True)
    for img in (origem / "images").iterdir():
        if img.name not in fora:
            _copiar(img, dest / "test" / "images" / img.name)
            lbl = origem / "labels" / (img.stem + ".txt")
            if lbl.exists():
                _copiar(lbl, dest / "test" / "labels" / lbl.name)
    (dest / "data.yaml").write_text(f"train: test/images\nval: test/images\ntest: test/images\n"
                                    f"nc: 3\nnames: {CLASSES}\n", encoding="utf-8")
    return dest / "data.yaml"


def main():
    util.baixar_prioridade()
    from ultralytics import YOLO
    metricas, tamanhos = [], []
    comum = teste_comum()
    sem_fundos = teste_sem_fundos()
    for exp in sorted(TREINOS.glob("*/FIM.txt")):
        pasta = exp.parent
        nome = pasta.name
        import yaml
        a = yaml.safe_load((pasta / "args.yaml").read_text(encoding="utf-8"))
        # o args.yaml guarda o caminho do treino (com a letra do disco daquele dia): vale só o nome da divisão
        imgsz, divisao = int(a["imgsz"]), Path(a["data"]).parent.name
        data = DATASET / divisao / "data.yaml"
        modelo = YOLO(str(pasta / "weights" / "best.pt"))
        alvos = [(divisao, data)]
        if nome in ("yolo11n_640_roboflow_por_quadro", "yolo11n_640_por_video"):
            alvos.append(("comum_quadro_video", comum))
        if nome in ("yolo11n_640_por_video", "yolo11n_640_por_video_ext"):
            alvos.append(("por_video_sem_fundos", sem_fundos))
        for div_teste, dy in alvos:
            for sc in (False, True):
                for l in validar(modelo, dy, imgsz, sc):
                    metricas.append({"modelo": nome, "divisao_treino": divisao, "divisao_teste": div_teste,
                                     "classe_unica": sc, "imgsz": imgsz, **l})
        tamanhos += por_tamanho(modelo, data.parent / "test", imgsz, nome)
        print(nome, "ok", flush=True)
    (SAIDAS / "tabelas").mkdir(parents=True, exist_ok=True)
    m = pd.DataFrame(metricas); t = pd.DataFrame(tamanhos)
    m.to_csv(SAIDAS / "tabelas" / "deteccao_metricas.csv", index=False)
    t.to_csv(SAIDAS / "tabelas" / "deteccao_por_tamanho.csv", index=False)
    util.salvar_json({"metricas": m.to_dict(orient="records"), "por_tamanho": t.to_dict(orient="records")},
                     SAIDAS / "deteccao_resumo.json")
    print(m[m.classe == "todas"].round(3).to_string())


if __name__ == "__main__":
    main()
