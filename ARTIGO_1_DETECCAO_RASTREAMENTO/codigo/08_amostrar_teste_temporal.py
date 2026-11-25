"""Monta o conjunto de teste temporal (Artigo 1): quadros de 2024-11 a 2026 em vistas fora do treino.

O conjunto anotado do PROSHEA cobre jun–set/2024 (vistas 2, 6 e o início da 3). Para medir a
generalização no tempo e entre enquadramentos, sorteia quadros diurnos (sem IR) das vistas 3
(nov/2024–jul/2025), 4 (mar–abr/2026) e 5 (abr–jun/2026):

- metade ao acaso (estratificada por mês e faixa horária), para não depender do detector;
- metade entre quadros em que o detector principal acusa ao menos um item com confiança >= 0,25,
  para haver instâncias suficientes (o lixo é esparso).

Grava em TRABALHO/teste_temporal: images/ (1920x1080 JPEG), labels_pre/ (pré-rótulos YOLO do
modelo, conf >= 0,25), lista.csv (origem de cada quadro, estrato e modo de sorteio) e um
data.yaml. Os pré-rótulos são o ponto de partida da revisão humana (Roboflow, CVAT ou
LabelImg); a avaliação final usa labels/ revisados. Nada aqui é verdade de campo até a revisão.

Uso: python 08_amostrar_teste_temporal.py --modelo <best.pt> [--por-vista 80]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, sol, util, video  # noqa: E402

DEST = config.TRABALHO / "teste_temporal"
PERIODOS = {3: ("2024-11-01", "2025-07-12"), 4: ("2026-03-03", "2026-04-19"), 5: ("2026-04-19", "2026-06-14")}
CLASSES = ["non-plastic", "plastic", "unidentified"]


def candidatos(vista: int, rng) -> pd.DataFrame:
    inv = pd.read_csv(config.DADOS / "inventario" / "inventario.csv", parse_dates=["inicio"])
    vis = pd.read_csv(config.DADOS / "vistas" / "vistas.csv")
    d = inv.merge(vis[["id", "vista", "ir"]], on="id")
    a, b = PERIODOS[vista]
    d = d[(d.vista == vista) & ~d.ir & (d.inicio >= a) & (d.inicio < b) & (d.dur_s >= 1700)]
    d = d.assign(mes=d.inicio.dt.to_period("M"), faixa=pd.cut(d.inicio.dt.hour, [0, 9, 12, 15, 24], right=False))
    return d.sample(frac=1.0, random_state=int(rng.integers(1e9)))


def quadro_diurno(r, rng):
    na, po = sol.nascer_por(r.inicio.date())
    lo = max(0, int((na - r.inicio.to_pydatetime()).total_seconds()) + 1800)
    hi = min(int(r.dur_s) - 5, int((po - r.inicio.to_pydatetime()).total_seconds()) - 1800)
    if hi <= lo:
        return None
    return int(rng.integers(lo, hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--por-vista", type=int, default=80)
    a = ap.parse_args()
    util.baixar_prioridade()
    from ultralytics import YOLO
    modelo = YOLO(a.modelo)
    rng = np.random.default_rng(config.SEMENTE + 7)
    (DEST / "images").mkdir(parents=True, exist_ok=True); (DEST / "labels_pre").mkdir(parents=True, exist_ok=True)
    lista = []
    for vista in PERIODOS:
        cand = candidatos(vista, rng)
        alvo = {"aleatorio": a.por_vista // 2, "com_deteccao": a.por_vista - a.por_vista // 2}
        feitos = {"aleatorio": 0, "com_deteccao": 0}
        usados = set()
        for r in cand.itertuples():
            if all(feitos[m] >= alvo[m] for m in alvo):
                break
            if r.id in usados:
                continue
            k = quadro_diurno(r, rng)
            if k is None:
                continue
            q = video.quadro_em(r.caminho, r.inicio.to_pydatetime(), k)
            if q is None or cv2.cvtColor(cv2.resize(q.imagem, (160, 90)), cv2.COLOR_BGR2HSV)[..., 1].mean() < 8:
                continue
            res = modelo.predict(q.imagem, imgsz=640, conf=0.25, verbose=False, device="cpu")[0]
            n_det = len(res.boxes)
            modo = "aleatorio" if feitos["aleatorio"] < alvo["aleatorio"] else "com_deteccao"
            if modo == "com_deteccao" and n_det == 0:
                continue
            usados.add(r.id)
            nome = f"v{vista}_{r.id[:14]}_k{k:04d}"
            cv2.imwrite(str(DEST / "images" / f"{nome}.jpg"), q.imagem, [cv2.IMWRITE_JPEG_QUALITY, 95])
            linhas = []
            for (cx, cy, w, h), c in zip(res.boxes.xywhn.numpy(), res.boxes.cls.numpy()):
                linhas.append(f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            (DEST / "labels_pre" / f"{nome}.txt").write_text("\n".join(linhas), encoding="utf-8")
            feitos[modo] += 1
            lista.append({"imagem": nome, "vista": vista, "id": r.id, "k": k, "instante": q.instante, "modo": modo,
                          "n_pre": n_det, "mes": str(r.mes)})
        print(vista, feitos, flush=True)
    pd.DataFrame(lista).to_csv(DEST / "lista.csv", index=False)
    (config.DADOS / "anotacoes").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(lista).to_csv(config.DADOS / "anotacoes" / "teste_temporal_lista.csv", index=False)
    (DEST / "data.yaml").write_text(f"test: images\nnc: 3\nnames: {CLASSES}\n", encoding="utf-8")  # relativo ao data.yaml
    (DEST / "classes.txt").write_text("\n".join(CLASSES), encoding="utf-8")


if __name__ == "__main__":
    main()
