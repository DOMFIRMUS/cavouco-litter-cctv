"""Rastreamento e contagem sobre as detecções salvas pelo processamento do acervo.

Lê ``det.parquet`` e ``quadros.parquet`` de uma gravação, roda o rastreador
escolhido nos quadros que foram ao detector (inclusive os sem detecção, para
envelhecer as trilhas corretamente) e resume as trilhas com a geometria da
vista (``contagem.resumir``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, contagem, geometria
from .processar import pasta_saida
from .rastreamento import RASTREADORES, costurar

ESCALA_FLUXO = config.LARGURA / 480.0     # fluxo medido na imagem 480x270


def quadros_detectados(quadros: pd.DataFrame, passo_dia: int) -> np.ndarray:
    q = quadros[(quadros.dia) & (~quadros.ir) & (quadros.k % passo_dia == 0)]
    return np.sort(q.k.values)


def deriva_por_quadro(quadros: pd.DataFrame, ks: np.ndarray) -> np.ndarray | None:
    """Deriva do fluxo óptico (px/s na resolução original), interpolada nos quadros ks."""
    if "fluxo_dx" not in quadros:
        return None
    f = quadros.dropna(subset=["fluxo_dx"])
    f = f[f.fluxo_n >= 5]
    if len(f) < 2:
        return None
    dx = np.interp(ks, f.k, f.fluxo_dx) * ESCALA_FLUXO
    dy = np.interp(ks, f.k, f.fluxo_dy) * ESCALA_FLUXO
    return np.stack([dx, dy], 1)


def rastrear(det: pd.DataFrame, ks: np.ndarray, rastreador: str = "deriva", deriva: np.ndarray | None = None,
             conf_min: float = 0.10, passo: float = 2.0, costura: bool = True, **params) -> list[dict]:
    """Configuração única do rastreamento, a mesma da validação (Artigo 1) e das séries (Artigo 2):
    trilhas fechadas após max(6 s, 3 intervalos) sem detecção; com costura, os fragmentos (>= 2 detecções)
    são ligados por ``costurar`` (lacunas até max(20 s, 6 intervalos)) e ficam as trilhas com >= 3."""
    params.setdefault("idade_max", max(6.0, 3.0 * passo))
    rt = RASTREADORES[rastreador](**params)
    det = det[det.conf >= conf_min]
    grupos = {k: g[["x1", "y1", "x2", "y2", "conf", "cls"]].to_numpy(np.float32) for k, g in det.groupby("k")}
    vazio = np.zeros((0, 6), np.float32)
    for i, k in enumerate(ks):
        rt.atualizar(float(k), grupos.get(k, vazio), None if deriva is None else deriva[i])
    if costura:
        return costurar(rt.finalizar(min_det=2), gap_max=max(20.0, 6.0 * passo))
    return rt.finalizar()


def processar_gravacao(id_: str, vista: int | None, rastreador: str = "deriva", usar_fluxo: bool = False,
                       passo_dia: int = 2, costura: bool = True, **params) -> pd.DataFrame:
    """Resumo por trilha de uma gravação (vazio se não houver detecções)."""
    pasta = pasta_saida(id_)
    det = pd.read_parquet(pasta / "det.parquet")
    quadros = pd.read_parquet(pasta / "quadros.parquet")
    ks = quadros_detectados(quadros, passo_dia)
    if not len(ks):
        return pd.DataFrame()
    der = deriva_por_quadro(quadros, ks) if usar_fluxo else None
    trs = rastrear(det, ks, rastreador, der, passo=passo_dia, costura=costura, **params)
    med = np.nanmedian(der, 0) if der is not None else None
    geom = geometria.da_vista(vista, med)
    inicio = pd.to_datetime(id_[:14], format="%Y%m%d%H%M%S")
    df = contagem.resumir(trs, geom, t0_arquivo=inicio)
    if len(df):
        df.insert(0, "id", id_)
        df.insert(1, "vista", vista)
    return df
