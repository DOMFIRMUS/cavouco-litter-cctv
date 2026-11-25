"""Nível d'água relativo medido pela câmera e comparação com a maré prevista (Artigo 2).

Para cada vista com transecto de muro, monta a sequência de miniaturas
(1/min) das gravações processadas, estima a posição da linha d'água ao longo
do transecto (``cavouco.nivel``) e compara com a maré astronômica prevista
para o Porto do Recife (``DADOS/externos/mare_prevista_recife_10min.csv``):
defasagem por correlação cruzada, regressão linear (px por metro de maré) e
resíduos. Nível em px é medido a partir do topo do muro: valores MENORES =
água MAIS ALTA, por isso a comparação usa −nível.

Uso: python 02_nivel_camera.py [--trabalho <disco de dados>\\CAVOUCO_PROCESSAMENTO]
Saídas: saidas/tabelas/nivel_camera_<vista>.csv, saidas/nivel_resumo.json,
saidas/figuras/figS_nivel_mare.(pdf|png)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, estilo, geometria, nivel, util  # noqa: E402

SAIDAS = config.ARTIGO2 / "saidas"


def miniaturas_vista(trabalho: Path, ids: list[str]):
    out = []
    for i in ids:
        arq = trabalho / "proc" / i[:6] / i / "miniaturas.npz"
        if not arq.exists():
            continue
        z = np.load(arq)
        t0 = pd.Timestamp(i[:14])
        for k in z.files:
            if k.startswith("k"):
                out.append((np.datetime64(t0 + pd.Timedelta(seconds=int(k[1:]))), z[k]))
    return out


def comparar_mare(niv: pd.DataFrame, mare: pd.DataFrame, max_lag_min: int = 180) -> dict:
    s = niv.set_index("instante").nivel_px.resample("10min").median()
    m = mare.set_index("instante").mare_m.reindex(s.index)
    ok = s.notna() & m.notna()
    if ok.sum() < 30:
        return {"n": int(ok.sum())}
    melhor = (0, -2.0)
    for lag in range(-max_lag_min, max_lag_min + 1, 10):     # nível da câmera atrasado em relação à maré
        mm = mare.set_index("instante").mare_m.shift(freq=f"{lag}min").reindex(s.index)
        k = s.notna() & mm.notna()
        r = np.corrcoef(-s[k], mm[k])[0, 1]
        if r > melhor[1]:
            melhor = (lag, r)
    lag, r = melhor
    mm = mare.set_index("instante").mare_m.shift(freq=f"{lag}min").reindex(s.index)
    k = s.notna() & mm.notna()
    b, a = np.polyfit(mm[k], -s[k], 1)
    return {"n": int(k.sum()), "defasagem_min": int(lag), "r": float(r), "r2": float(r * r),
            "px_por_m": float(b), "amplitude_px": float(np.nanpercentile(s, 95) - np.nanpercentile(s, 5))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trabalho", default=str(config.TRABALHO))
    a = ap.parse_args()
    util.baixar_prioridade()
    estilo.configurar()
    import matplotlib.pyplot as plt
    trabalho = Path(a.trabalho)
    vistas = pd.read_csv(config.DADOS / "vistas" / "vistas.csv")
    mare = pd.read_csv(config.DADOS / "externos" / "mare_prevista_recife_10min.csv", parse_dates=["instante"])
    feitos = {p.name for p in util.listar_concluidos(trabalho / "proc")}
    resumo, series = {}, {}
    for v, g in geometria.carregar().items():
        if not g.get("muro"):
            continue
        ids = sorted(set(vistas[vistas.vista_periodo == v].id) & feitos)
        if not ids:
            continue
        niv = nivel.serie_borda(miniaturas_vista(trabalho, ids), g["muro"])
        niv = niv[niv.borda > 0.5]
        (SAIDAS / "tabelas").mkdir(parents=True, exist_ok=True)
        niv.to_csv(SAIDAS / "tabelas" / f"nivel_camera_vista{v}.csv", index=False)
        resumo[v] = comparar_mare(niv, mare)
        series[v] = niv
        print(v, resumo[v], flush=True)
    util.salvar_json(resumo, SAIDAS / "nivel_resumo.json")
    if series:
        fig, axs = plt.subplots(len(series), 1, figsize=(estilo.LARGURA["toda"], 50 * estilo.MM * len(series)),
                                squeeze=False)
        for ax, (v, niv) in zip(axs[:, 0], series.items()):
            t0, t1 = niv.instante.min(), niv.instante.max()
            mm = mare[(mare.instante >= t0) & (mare.instante <= t1)]
            ax.plot(niv.instante, -niv.nivel_px, ".", ms=1.5, color=estilo.SERIES[0], label="camera water line (−px)")
            ax2 = ax.twinx()
            ax2.plot(mm.instante, mm.mare_m, color=estilo.SERIES[1], lw=1, label="predicted tide (m)")
            ax.set_ylabel("−water-line position (px)"); ax2.set_ylabel("Predicted tide (m)")
            ax.set_title(f"View {v}: r = {resumo[v].get('r', np.nan):.2f}, lag = {resumo[v].get('defasagem_min', 0)} min")
        estilo.salvar(fig, SAIDAS / "figuras" / "figS_nivel_mare")


if __name__ == "__main__":
    main()
