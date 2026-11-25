"""Variáveis hidrológicas e de qualidade estimadas da própria imagem.

Calculadas em imagens reduzidas (480x270) durante o processamento do acervo,
para não precisar decodificar o vídeo de novo:

- ``estatisticas``: brilho, saturação média (modo infravermelho noturno tem
  saturação ~0), nitidez (variância do laplaciano: gotas na lente, foco) e
  fração de pixels saturados (reflexo especular);
- ``fluxo_grade``: deslocamento de pontos rastreados por Lucas–Kanade entre
  dois quadros (com verificação ida-e-volta), resumido por célula de uma
  grade 6x8 — sobre a água, os pontos que se movem são detritos e folhas
  carregados pela corrente, de modo que a mediana dá a direção e a
  velocidade da deriva superficial; pontos parados (margens, reflexos) são
  descartados por um limiar de deslocamento;
- ``energia_grade``: média do valor absoluto da diferença entre dois quadros
  por célula, depois de suavização leve — sobe com anéis de gotas de chuva e
  ondulação, e serve de indicador de chuva no local.

O nível d'água é estimado depois, a partir das miniaturas guardadas a cada
60 s, na posição da linha d'água sobre o muro do canal (``nivel.py``).
"""
from __future__ import annotations

import cv2
import numpy as np

GRADE = (6, 8)          # linhas x colunas
REDUZIDA = (480, 270)   # largura x altura


def reduzir(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, REDUZIDA, interpolation=cv2.INTER_AREA)


def estatisticas(img_red: np.ndarray) -> dict:
    hsv = cv2.cvtColor(img_red, cv2.COLOR_BGR2HSV)
    g = cv2.cvtColor(img_red, cv2.COLOR_BGR2GRAY)
    return {
        "brilho": float(g.mean()),
        "saturacao": float(hsv[..., 1].mean()),
        "nitidez": float(cv2.Laplacian(g, cv2.CV_32F).var()),
        "frac_saturada": float((g >= 250).mean()),
        "frac_escura": float((g <= 10).mean()),
    }


def modo_ir(stats: dict, limiar_sat: float = 8.0) -> bool:
    return stats["saturacao"] < limiar_sat


def _celula(x, y):
    h, w = REDUZIDA[1], REDUZIDA[0]
    return (np.clip((y * GRADE[0] / h).astype(int), 0, GRADE[0] - 1),
            np.clip((x * GRADE[1] / w).astype(int), 0, GRADE[1] - 1))


def fluxo_grade(g0: np.ndarray, g1: np.ndarray, desloc_min: float = 0.6, max_pontos: int = 400):
    """Deriva superficial entre dois quadros cinza reduzidos.

    Devolve (grade (6, 8, 3) com dx, dy medianos e nº de pontos móveis por
    célula; resumo global dict). Unidades: pixels da imagem reduzida (×4 para
    a resolução original) por intervalo entre os quadros.
    """
    grade = np.zeros((*GRADE, 3), np.float32)
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=max_pontos, qualityLevel=0.01, minDistance=6, blockSize=5)
    if p0 is None or len(p0) < 5:
        return grade, {"fluxo_dx": np.nan, "fluxo_dy": np.nan, "fluxo_n": 0, "fluxo_n_total": 0}
    lk = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **lk)
    pr, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((p0 - pr).reshape(-1, 2), axis=1) < 0.5)
    a = p0.reshape(-1, 2)[ok]; b = p1.reshape(-1, 2)[ok]
    d = b - a
    mov = np.linalg.norm(d, axis=1) >= desloc_min
    resumo = {"fluxo_n_total": int(ok.sum()), "fluxo_n": int(mov.sum())}
    if mov.sum() >= 3:
        resumo["fluxo_dx"], resumo["fluxo_dy"] = (float(v) for v in np.median(d[mov], 0))
    else:
        resumo["fluxo_dx"] = resumo["fluxo_dy"] = np.nan
    if mov.any():
        r, c = _celula(a[mov, 0], a[mov, 1])
        for i in range(GRADE[0]):
            for j in range(GRADE[1]):
                m = (r == i) & (c == j)
                if m.any():
                    grade[i, j, :2] = np.median(d[mov][m], 0)
                    grade[i, j, 2] = m.sum()
    return grade, resumo


def energia_grade(g0: np.ndarray, g1: np.ndarray) -> np.ndarray:
    """Média de |g1 − g0| por célula (após suavização gaussiana 3x3)."""
    d = cv2.absdiff(cv2.GaussianBlur(g0, (3, 3), 0), cv2.GaussianBlur(g1, (3, 3), 0)).astype(np.float32)
    h, w = d.shape
    return d[: h // GRADE[0] * GRADE[0], : w // GRADE[1] * GRADE[1]].reshape(
        GRADE[0], h // GRADE[0], GRADE[1], w // GRADE[1]).mean((1, 3))
