"""Treina os detectores comparados no Artigo 1 (fila retomável).

Cada experimento = arquitetura × tamanho de entrada × divisão do conjunto.
A fila está em ordem de prioridade: o primeiro (YOLO11n, 640, divisão por
vídeo) é o modelo usado no processamento do acervo. Experimentos concluídos
(com ``weights/best.pt`` e ``FIM.txt``) são pulados; interrompidos são
retomados a partir de ``weights/last.pt``.

Uso:  python 02_treinar_detectores.py [--so N] [--epocas 60]
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, util  # noqa: E402

DATASET = config.TRABALHO / "dataset_proshea"
TREINOS = config.TRABALHO / "treinos"
BASES = config.TRABALHO / "modelos_base"

EXPERIMENTOS = [
    # (nome, pesos iniciais COCO, imgsz, divisão); o índice 0 é o principal (--so 0 no orquestrador).
    # Depois dele, primeiro os que sustentam os resultados centrais (vazamento e generalização temporal).
    ("yolo11n_640_por_video", "yolo11n.pt", 640, "por_video"),
    ("yolo11n_640_roboflow_por_quadro", "yolo11n.pt", 640, "roboflow_por_quadro"),
    ("yolo11n_640_temporal", "yolo11n.pt", 640, "temporal"),
    # dados externos (02b_preparar_externos.py): pré-treino em lixo flutuante de rios túrbidos + conjunto sintético do
    # PROSHEA (classes lixo/vegetação) e ajuste fino nas 3 classes do PROSHEA; "@nome" = best.pt de outro experimento
    ("yolo11n_640_externo_pre", "yolo11n.pt", 640, "externo"),
    ("yolo11n_640_por_video_ext", "@yolo11n_640_externo_pre", 640, "por_video"),
    ("yolo26n_640_por_video", "yolo26n.pt", 640, "por_video"),
    ("yolov8n_640_por_video", "yolov8n.pt", 640, "por_video"),
    ("yolo11s_640_por_video", "yolo11s.pt", 640, "por_video"),
    ("yolo11n_960_por_video", "yolo11n.pt", 960, "por_video"),
    ("yolo26s_640_por_video", "yolo26s.pt", 640, "por_video"),
    # mais três gerações (pedido do Jean, 30/10/2026: dez modelos no mesmo teste sem vazamento): a família YOLOv5 do
    # trabalho anterior do PROSHEA (versão sem âncoras), a YOLOv10 sem NMS e a YOLO12 com atenção
    ("yolov5nu_640_por_video", "yolov5nu.pt", 640, "por_video"),
    ("yolov10n_640_por_video", "yolov10n.pt", 640, "por_video"),
    ("yolo12n_640_por_video", "yolo12n.pt", 640, "por_video"),
]

# Aumentos: sem inversão vertical (o céu refletido e a perspectiva do canal têm
# orientação fixa); escala moderada; mosaico desligado nas últimas épocas.
HIPER = dict(fliplr=0.5, flipud=0.0, degrees=0.0, scale=0.5, translate=0.1, mosaic=1.0, close_mosaic=10,
             hsv_h=0.015, hsv_s=0.6, hsv_v=0.4)


def _travar(pasta: Path) -> bool:
    """Marca o experimento como em andamento (EM_ANDAMENTO.pid); False se outro processo vivo já o treina.
    Permite rodar duas filas ao mesmo tempo (orquestrador e RODAR_TREINOS_COMPARACAO.bat) sem conflito."""
    import os
    import psutil
    trava = pasta / "EM_ANDAMENTO.pid"
    if trava.exists():
        try:
            p = psutil.Process(int(trava.read_text().strip()))
            if p.pid != os.getpid() and "02_treinar_detectores" in " ".join(p.cmdline()):
                return False
        except (ValueError, psutil.Error):
            pass  # trava velha: o processo que a criou já terminou
    pasta.mkdir(parents=True, exist_ok=True)
    trava.write_text(str(os.getpid()), encoding="utf-8")
    return True


# Modelos que ocupam ~9 GB de memória no treino (cache em RAM + ativações): treinam sozinhos. Em 03/11/2026 o YOLO11n
# a 960 px e o YOLO26s juntos comprometeram 35 GB nos 16 GB do notebook; os dois entraram em paginação e o disco USB
# passou a recusar leituras por falta de memória.
GRANDES = {"yolo11s_640_por_video", "yolo11n_960_por_video", "yolo26s_640_por_video"}


def _em_treino() -> list[str]:
    """Experimentos que outros processos estão treinando agora (trava EM_ANDAMENTO.pid de processo vivo)."""
    import os
    import psutil
    out = []
    for nome in util.tentar(os.listdir, TREINOS):
        trava = TREINOS / nome / "EM_ANDAMENTO.pid"
        if not util.existe(trava):
            continue
        try:
            p = psutil.Process(int(util.tentar(trava.read_text).strip()))
            if p.pid != os.getpid() and "02_treinar_detectores" in " ".join(p.cmdline()):
                out.append(nome)
        except (ValueError, psutil.Error):
            pass
    return out


def _pode_iniciar(nome: str) -> bool:
    """No máximo dois treinos ao mesmo tempo, e um modelo de GRANDES só com a máquina livre."""
    outros = [o for o in _em_treino() if o != nome]
    if len(outros) >= 2:
        return False
    return not outros or (nome not in GRANDES and not any(o in GRANDES for o in outros))


def _reapontar(last: Path, pasta: Path, divisao: str) -> None:
    """Grava no checkpoint os caminhos atuais do conjunto e da pasta do treino. O Ultralytics retoma nos caminhos
    gravados, e a letra do disco de dados muda quando ele é religado (E: -> G: em 03/11/2026): sem isto, o treino
    retomado gravaria noutro disco."""
    import os
    import torch
    ck = torch.load(last, map_location="cpu", weights_only=False)
    args = ck.get("train_args") or {}
    novos = {"data": str(DATASET / divisao / "data.yaml"), "project": str(TREINOS), "save_dir": str(pasta),
             "model": str(last), "resume": str(last)}
    if all(str(args.get(k)) == v for k, v in novos.items()):
        return
    print(f"[caminhos] {pasta.name}: checkpoint em {args.get('save_dir')} -> {pasta}", flush=True)
    args.update(novos)
    ck["train_args"] = args
    tmp = last.with_name("last_reapontado.tmp")
    torch.save(ck, tmp)
    os.replace(tmp, last)


def treinar(nome, pesos, imgsz, divisao, epocas, lote, nucleos):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(nucleos)
    pasta = TREINOS / nome
    if (pasta / "FIM.txt").exists():
        print(f"[pula] {nome} já concluído", flush=True)
        return
    if pesos.startswith("@"):                      # parte do melhor modelo de outro experimento (pré-treino)
        base = TREINOS / pesos[1:]
        if not (base / "FIM.txt").exists():
            print(f"[espera] {nome}: o pré-treino {pesos[1:]} ainda não terminou", flush=True)
            return
        pesos = str(base / "weights" / "best.pt")
    if not (DATASET / divisao / "data.yaml").exists():
        print(f"[pula] {nome}: falta o conjunto {divisao}", flush=True)
        return
    avisou = False
    while True:
        if not _pode_iniciar(nome):                 # memória: ver GRANDES
            if not avisou:
                print(f"[espera] {nome}: aguardando vaga (treinos em curso: {', '.join(_em_treino())})", flush=True)
                avisou = True
            time.sleep(240 + random.uniform(0, 120))
            continue
        if not _travar(pasta):
            print(f"[pula] {nome} em treino por outro processo", flush=True)
            return
        if _pode_iniciar(nome):                     # outra fila pode ter começado no mesmo instante
            break
        (pasta / "EM_ANDAMENTO.pid").unlink(missing_ok=True)
    try:
        last = pasta / "weights" / "last.pt"
        if last.exists():
            print(f"[retoma] {nome}", flush=True)
            _reapontar(last, pasta, divisao)
            YOLO(str(last)).train(resume=True)
        else:
            print(f"[inicia] {nome}", flush=True)
            modelo = YOLO(pesos)  # cwd = BASES: usa o arquivo local ou baixa o oficial
            # o conjunto externo (~8 mil imagens) não cabe na RAM junto com o resto do processamento: cache em disco
            modelo.train(data=str(DATASET / divisao / "data.yaml"), imgsz=imgsz, epochs=epocas, patience=20,
                         batch=lote, workers=2, cache="disk" if divisao == "externo" else "ram", device="cpu",
                         project=str(TREINOS), name=nome,
                         exist_ok=True, seed=config.SEMENTE, deterministic=False, amp=False, plots=True,
                         verbose=False, **HIPER)
        (pasta / "FIM.txt").write_text("ok", encoding="utf-8")
    finally:
        (pasta / "EM_ANDAMENTO.pid").unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=None, help="roda só os experimentos de índice N (0 = principal); vários: 3,4")
    ap.add_argument("--epocas", type=int, default=60)
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--nucleos", type=int, default=8)
    ap.add_argument("--prioridade", default="abaixo", choices=["abaixo", "ociosa", "normal"])
    a = ap.parse_args()
    if a.prioridade != "normal":
        util.baixar_prioridade(a.prioridade)
    BASES.mkdir(parents=True, exist_ok=True)
    import os
    os.chdir(BASES)  # o Ultralytics baixa aqui os pesos COCO que faltarem
    fila = EXPERIMENTOS if a.so is None else [EXPERIMENTOS[int(i)] for i in str(a.so).split(",")]
    for nome, pesos, imgsz, divisao in fila:
        treinar(nome, pesos, imgsz, divisao, a.epocas, a.lote, a.nucleos)


if __name__ == "__main__":
    main()
