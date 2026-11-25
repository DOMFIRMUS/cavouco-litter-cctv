"""Nível d'água relativo medido na imagem (linha d'água sobre o muro do canal).

Em cada vista há um transecto (``muro`` na geometria, pixels 1920x1080) que
começa no topo do muro e entra na água, perpendicular à linha d'água. O muro
é estático entre miniaturas consecutivas (uma por minuto), enquanto a água
varia (ondulação, reflexos, detritos). Numa janela de ``janela`` miniaturas o
perfil do desvio-padrão temporal ao longo do transecto é baixo no muro e alto
na água; a posição da linha d'água é o ponto de mudança que melhor separa o
perfil em dois patamares (ajuste de degrau por mínimos quadrados). A posição
é dada em pixels ao longo do transecto, medidos a partir do topo do muro:
quanto MENOR, mais alta a água.

A conversão para metros não é possível sem medidas do muro; o nível relativo
é comparado com a maré prevista (regressão por vista), o que dá a escala
px/m e a defasagem da maré no canal.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .hidro_imagem import REDUZIDA


def amostrar(img_gray: np.ndarray, p0, p1, n: int = 160) -> np.ndarray:
    """Intensidade ao longo do segmento p0→p1 (coordenadas da imagem reduzida)."""
    x = np.linspace(p0[0], p1[0], n, dtype=np.float32)
    y = np.linspace(p0[1], p1[1], n, dtype=np.float32)
    # média numa faixa de ±3 px perpendicular ao transecto, para robustez a ruído
    d = np.array([p1[1] - p0[1], -(p1[0] - p0[0])], np.float32)
    d /= max(1e-6, np.linalg.norm(d))
    perfis = [cv2.remap(img_gray.astype(np.float32), (x + o * d[0]).reshape(1, -1), (y + o * d[1]).reshape(1, -1),
                        cv2.INTER_LINEAR).ravel() for o in (-3, -1.5, 0, 1.5, 3)]
    return np.mean(perfis, 0)


def degrau(perfil: np.ndarray, margem: int = 5) -> tuple[int, float]:
    """Índice do ponto de mudança (baixo → alto) e contraste (razão entre patamares)."""
    p = np.asarray(perfil, float)
    n = len(p)
    c1 = np.cumsum(p); c2 = np.cumsum(p * p)
    melhor, idx = np.inf, None
    for i in range(margem, n - margem):
        a, b = p[:i], p[i:]
        sse = (c2[i - 1] - c1[i - 1] ** 2 / i) + ((c2[-1] - c2[i - 1]) - (c1[-1] - c1[i - 1]) ** 2 / (n - i))
        if sse < melhor and b.mean() > a.mean():
            melhor, idx = sse, i
    if idx is None:
        return -1, np.nan
    return idx, float(p[idx:].mean() / max(1e-6, p[:idx].mean()))


def perfis_de(miniaturas, muro, n: int = 160):
    """Perfis ao longo do transecto para uma sequência [(instante, jpeg_bytes), ...]."""
    esc = REDUZIDA[0] / 1920.0
    p0 = np.array(muro[0], float) * esc; p1 = np.array(muro[1], float) * esc
    inst, perfis, medios = [], [], []
    for t, jpg in miniaturas:
        g = cv2.imdecode(np.asarray(jpg), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        inst.append(t); perfis.append(amostrar(g, p0, p1, n)); medios.append(float(g.mean()))
    passo_px = np.linalg.norm(p1 - p0) / esc / (n - 1)   # px da imagem original por amostra
    return np.array(inst), np.array(perfis), passo_px, np.array(medios)


def serie_borda(miniaturas, muro, n: int = 160, janela: int = 3, salto_max: int = 4, penal: float = 0.08,
                max_lacuna_s: float = 180.0) -> pd.DataFrame:
    """Linha d'água como a borda espacial mais forte ao longo do transecto, com continuidade temporal.

    1. perfil de intensidade da mediana de ``janela`` miniaturas consecutivas (remove detritos que passam);
    2. magnitude do gradiente ao longo do transecto (derivada gaussiana), normalizada por instante;
    3. caminho ótimo no tempo (Viterbi): maximiza a soma das bordas menos ``penal`` × |salto|,
       com saltos de no máximo ``salto_max`` amostras entre minutos consecutivos; uma lacuna maior
       que ``max_lacuna_s`` reinicia o caminho.
    Valores em px da imagem original a partir do topo do muro (menor = água mais alta).
    """
    from scipy.ndimage import gaussian_filter1d
    inst, P, passo_px, medios = perfis_de(sorted(miniaturas, key=lambda x: x[0]), muro, n)
    if len(inst) < 3:
        return pd.DataFrame(columns=["instante", "nivel_px", "borda", "brilho"])
    T = len(inst)
    Pm = np.array([np.median(P[max(0, i - janela // 2):i + janela // 2 + 1], 0) for i in range(T)])
    G = np.abs(gaussian_filter1d(Pm, 2.0, axis=1, order=1))
    G[:, :4] = 0; G[:, -4:] = 0
    G = G / np.maximum(1e-6, G.max(1, keepdims=True))
    lac = np.r_[True, np.diff(inst) / np.timedelta64(1, "s") > max_lacuna_s]
    caminho = np.zeros(T, int)
    ini = 0
    for fim in list(np.where(lac)[0][1:]) + [T]:
        seg = G[ini:fim]
        L = len(seg)
        V = seg[0].copy(); B = np.zeros((L, n), int)
        desl = np.arange(-salto_max, salto_max + 1)
        for t in range(1, L):
            cand = np.full((len(desl), n), -np.inf)
            for i, d in enumerate(desl):
                lo, hi = max(0, d), min(n, n + d)
                cand[i, lo:hi] = V[lo - d:hi - d] - penal * abs(d)
            arg = cand.argmax(0)
            B[t] = np.arange(n) - desl[arg]
            V = cand[arg, np.arange(n)] + seg[t]
        s = int(V.argmax())
        for t in range(L - 1, -1, -1):
            caminho[ini + t] = s
            s = B[t, s]
        ini = fim
    return pd.DataFrame({"instante": inst, "nivel_px": caminho * passo_px,
                         "borda": G[np.arange(T), caminho], "brilho": medios})


def serie(miniaturas, muro, janela: int = 5, n: int = 160, max_lacuna_s: float = 180.0) -> pd.DataFrame:
    """Nível relativo para uma sequência temporal de miniaturas [(instante, jpeg), ...].

    A janela temporal só junta miniaturas consecutivas sem lacuna maior que
    ``max_lacuna_s`` (troca de arquivo, falha de gravação). ``muro`` em pixels
    1920x1080.
    """
    inst, P, passo_px, medios = perfis_de(sorted(miniaturas, key=lambda x: x[0]), muro, n)
    linhas = []
    for i, t in enumerate(inst):
        a, b = i, i + 1
        while a > 0 and i - a < janela // 2 and (inst[a] - inst[a - 1]) / np.timedelta64(1, "s") <= max_lacuna_s:
            a -= 1
        while b < len(inst) and b - i <= janela // 2 and (inst[b] - inst[b - 1]) / np.timedelta64(1, "s") <= max_lacuna_s:
            b += 1
        if b - a < 3:
            continue
        dp = P[a:b].std(0)
        j, contraste = degrau(cv2.GaussianBlur(dp.reshape(1, -1), (1, 5), 0).ravel())
        linhas.append({"instante": t, "nivel_px": j * passo_px if j >= 0 else np.nan, "contraste": contraste,
                       "brilho": medios[i]})
    return pd.DataFrame(linhas)
