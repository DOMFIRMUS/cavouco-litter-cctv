"""Prepara o conjunto anotado PROSHEA para o Artigo 1.

O conjunto do Roboflow ("imagens-camera" v8, 2.615 imagens, 3 classes) foi
exportado em 640x640 esticado e dividido em treino/validação/teste por quadro,
de modo que quadros vizinhos do mesmo vídeo caem em subconjuntos diferentes.
Este script:

1. lê a legenda de data e hora (OSD) de cada imagem;
2. localiza no acervo a gravação e o quadro de origem (correlação com os
   quadros em ±4 s do horário lido) e salva o original 1920x1080;
3. reparte por vídeo de origem (nenhum vídeo em dois subconjuntos), com duas
   versões: aleatória estratificada por vídeo (principal) e temporal (teste =
   vídeos mais recentes);
4. grava o conjunto em <disco de dados>\\CAVOUCO_PROCESSAMENTO\\dataset_proshea e os
   metadados em DADOS/anotacoes/proshea_metadados.csv.

Os rótulos YOLO são normalizados e valem para a imagem em qualquer escala;
eles não são alterados.
"""
from __future__ import annotations

import pickle
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, osd, util, video  # noqa: E402

ORIGEM = Path(rf"{config.DISCO_DADOS}\Coding")     # exportação Roboflow imagens-camera v8, no disco de dados
DESTINO = config.TRABALHO / "dataset_proshea"
META = config.DADOS / "anotacoes" / "proshea_metadados.csv"
CLASSES = ["non-plastic", "plastic", "unidentified"]
LIMIAR_NCC = 0.95


def mascara_640() -> np.ndarray:
    """Exclui as legendas (nome da câmera e data/hora) da comparação."""
    m = np.ones((640, 640), np.uint8)
    m[0:40, 0:200] = 0
    m[590:640, 440:640] = 0
    return m


def ncc(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    a = a[m > 0].astype(np.float64); b = b[m > 0].astype(np.float64)
    a -= a.mean(); b -= b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def casar_arquivo(args):
    """Procura, num arquivo do acervo, o quadro original de cada imagem do grupo."""
    caminho, inicio, itens = args
    util.baixar_prioridade()
    m = mascara_640()
    idx = set()
    for it in itens:
        k = int((it["osd"] - inicio).total_seconds())
        idx.update(range(max(0, k - 4), k + 5))
    quadros = video.ler_indices(caminho, inicio, idx)
    peq = {k: cv2.cvtColor(cv2.resize(q.imagem, (640, 640), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
           for k, q in quadros.items()}
    res = []
    for it in itens:
        alvo = cv2.cvtColor(cv2.imread(it["img640"]), cv2.COLOR_BGR2GRAY)
        k0 = int((it["osd"] - inicio).total_seconds())
        melhor = (None, -1.0)
        for k in range(max(0, k0 - 4), k0 + 5):
            if k in peq:
                r = ncc(alvo, peq[k], m)
                if r > melhor[1]:
                    melhor = (k, r)
        k, r = melhor
        saida = None
        if k is not None and r >= LIMIAR_NCC:
            saida = str(DESTINO / "originais" / (Path(it["img640"]).stem + ".jpg"))
            cv2.imwrite(saida, quadros[k].imagem, [cv2.IMWRITE_JPEG_QUALITY, 95])
        res.append({**it, "arquivo": caminho, "indice": k, "ncc": r, "original": saida})
    return res


def ler_osd_todas(leitor, imagens):
    out = []
    for split, p in imagens:
        dt, c, mg = leitor.ler(cv2.imread(str(p)), ano="2024")
        out.append({"img640": str(p), "split_roboflow": split, "osd": dt, "osd_conf": c, "osd_margem": mg})
    return out


def repartir(df: pd.DataFrame, semente: int) -> pd.DataFrame:
    """Divide por vídeo: aleatória (70/15/15 das instâncias) e temporal."""
    rng = np.random.default_rng(semente)
    g = df.groupby("video").agg(n_inst=("n_inst", "sum"), t=("osd", "min")).reset_index()
    ordem = rng.permutation(len(g))
    alvo = g.n_inst.sum()
    acum, split_al = 0, {}
    for i in ordem:
        frac = acum / alvo
        split_al[g.video[i]] = "train" if frac < 0.70 else ("val" if frac < 0.85 else "test")
        acum += g.n_inst[i]
    g = g.sort_values("t")
    acum, split_tp = 0, {}
    for v, n in zip(g.video, g.n_inst):
        frac = acum / alvo
        split_tp[v] = "train" if frac < 0.70 else ("val" if frac < 0.80 else "test")
        acum += n
    df["split_video"] = df.video.map(split_al)
    df["split_temporal"] = df.video.map(split_tp)
    return df


def gravar_yolo(df: pd.DataFrame, coluna: str, nome: str):
    raiz = DESTINO / nome
    if raiz.exists():
        shutil.rmtree(raiz)
    for s in ("train", "val", "test"):
        (raiz / s / "images").mkdir(parents=True)
        (raiz / s / "labels").mkdir(parents=True)
    for r in df.itertuples():
        s = getattr(r, coluna)
        stem = Path(r.img640).stem
        src = r.original if isinstance(r.original, str) else r.img640
        dst = raiz / s / "images" / (stem + Path(src).suffix)
        try:
            dst.hardlink_to(src)
        except OSError:
            shutil.copy2(src, dst)
        shutil.copy2(r.rotulo, raiz / s / "labels" / (stem + ".txt"))
    # sem "path": o Ultralytics usa a pasta do data.yaml, e o conjunto continua valendo se o disco mudar de letra
    yaml = (f"train: train/images\nval: val/images\ntest: test/images\n"
            f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")
    (raiz / "data.yaml").write_text(yaml, encoding="utf-8")


def main():
    util.baixar_prioridade()
    (DESTINO / "originais").mkdir(parents=True, exist_ok=True)
    META.parent.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(config.DADOS / "inventario" / "inventario.csv", parse_dates=["inicio", "fim"])

    cache = config.TRABALHO / "leitor_osd_640_2024.pkl"
    if cache.exists():
        leitor = pickle.loads(cache.read_bytes())
    else:
        sub = inv[(inv.inicio >= "2024-06-01") & (inv.inicio < "2024-11-01") & (inv.ext == "dav")]
        leitor = osd.construir_leitor(sub, 640, 640, n_arquivos=45, semente=5, ano="2024")
        cache.write_bytes(pickle.dumps(leitor))

    imagens = [(s, p) for s in ("train", "valid", "test") for p in sorted((ORIGEM / s / "images").glob("*.jpg"))]
    blocos = [imagens[i::6] for i in range(6)]
    with ProcessPoolExecutor(3) as ex:
        lidas = [x for parte in ex.map(ler_osd_todas, [leitor] * 6, blocos) for x in parte]
    print(f"OSD lido em {sum(x['osd'] is not None for x in lidas)}/{len(lidas)} imagens", flush=True)

    # grupo por arquivo do acervo (testa atrasos de -2 a +2 s da legenda)
    inv_dav = inv.sort_values("inicio").reset_index(drop=True)
    ini = inv_dav.inicio.values
    grupos = defaultdict(list)
    sem_arquivo = []
    for it in lidas:
        if it["osd"] is None:
            sem_arquivo.append(it); continue
        t = np.datetime64(it["osd"])
        j = np.searchsorted(ini, t, side="right") - 1
        if j < 0 or not (inv_dav.fim.values[j] > t):
            sem_arquivo.append(it); continue
        r = inv_dav.iloc[j]
        grupos[(r.caminho, r.inicio.to_pydatetime())].append(it)
    tarefas = [(c, i, its) for (c, i), its in grupos.items()]
    print(f"{len(tarefas)} gravações de origem; {len(sem_arquivo)} imagens sem gravação/OSD", flush=True)
    with ProcessPoolExecutor(3) as ex:
        casadas = [x for parte in ex.map(casar_arquivo, tarefas) for x in parte]
    df = pd.DataFrame(casadas + [{**it, "arquivo": None, "indice": None, "ncc": np.nan, "original": None}
                                 for it in sem_arquivo])
    df["rotulo"] = [str(Path(p).parent.parent / "labels" / (Path(p).stem + ".txt")) for p in df.img640]

    def n_inst(p):
        try:
            return sum(1 for ln in open(p) if ln.strip())
        except OSError:
            return 0
    df["n_inst"] = df.rotulo.map(n_inst)
    # vídeo de origem: gravação casada; sem casamento, hora do OSD (ou o prefixo do nome)
    df["video"] = df.arquivo.fillna("")
    sem = df.video == ""
    df.loc[sem, "video"] = [("osd_" + o.strftime("%Y%m%d%H") + ("30" if o.minute >= 30 else "00"))
                            if isinstance(o, pd.Timestamp) or hasattr(o, "strftime") else "sem_osd_" + Path(p).name.split("_")[0]
                            for o, p in zip(df.osd[sem], df.img640[sem])]
    df = repartir(df, config.SEMENTE)
    df.to_csv(META, index=False)
    for coluna, nome in [("split_video", "por_video"), ("split_temporal", "temporal")]:
        gravar_yolo(df, coluna, nome)
    # versão original do Roboflow (divisão por quadro), para medir o efeito do vazamento
    df["split_quadro"] = df.split_roboflow.replace({"valid": "val"})
    gravar_yolo(df, "split_quadro", "roboflow_por_quadro")
    rec = df.original.notna().mean()
    print(f"originais 1080p recuperados: {df.original.notna().sum()}/{len(df)} ({rec:.1%}); "
          f"vídeos: {df.video.nunique()}")
    print(df.groupby("split_video").agg(imagens=("img640", "size"), instancias=("n_inst", "sum"), videos=("video", "nunique")))
    print(df.groupby("split_temporal").agg(imagens=("img640", "size"), instancias=("n_inst", "sum"),
                                           ini=("osd", "min"), fim=("osd", "max")))


if __name__ == "__main__":
    main()
