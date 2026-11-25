"""Geometria de cada enquadramento (vista), em pixels de 1920x1080.

Lida de ``DADOS/vistas/geometria_vistas.yaml``::

    vistas:
      3:
        descricao: zoom na água, muro à esquerda
        agua: [[x, y], ...]          # polígono da superfície da água
        linha: [[x1, y1], [x2, y2]]  # linha de contagem, de margem a margem
        jusante: [dx, dy]            # vetor que aponta para jusante (rumo ao Capibaribe)
        muro: [[x1, y1], [x2, y2]]   # transecto sobre o muro para a linha d'água (opcional)
        valida: true                 # false = vista sem a superfície do canal (excluída das séries)

Vistas sem entrada usam a geometria automática: sem polígono, linha
perpendicular à deriva média passando pelo centro da imagem.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import yaml

from . import config

ARQ = config.DADOS / "vistas" / "geometria_vistas.yaml"


@lru_cache(maxsize=1)
def carregar() -> dict:
    if not ARQ.exists():
        return {}
    d = yaml.safe_load(ARQ.read_text(encoding="utf-8")) or {}
    return {int(k): v for k, v in (d.get("vistas") or {}).items()}


def da_vista(vista: int | None, deriva_media: np.ndarray | None = None) -> dict:
    g = carregar().get(int(vista)) if vista is not None else None
    if g:
        return {"agua": g.get("agua"), "linha": g.get("linha"), "jusante": g.get("jusante", [1, 0]),
                "muro": g.get("muro"), "valida": g.get("valida", True), "automatica": False}
    v = np.asarray(deriva_media if deriva_media is not None else [1.0, 0.0], float)
    if not np.isfinite(v).all() or np.linalg.norm(v) == 0:
        v = np.array([1.0, 0.0])
    v /= np.linalg.norm(v)
    c = np.array([config.LARGURA / 2, config.ALTURA / 2])
    p = np.array([-v[1], v[0]]) * 2000
    return {"agua": None, "linha": [(c - p).tolist(), (c + p).tolist()], "jusante": v.tolist(),
            "muro": None, "valida": True, "automatica": True}
