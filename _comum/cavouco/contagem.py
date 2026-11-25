"""Contagem de itens a partir das trilhas.

Cada enquadramento da câmera tem uma geometria (``geometria.py``): polígono
da superfície da água, linha de contagem (de margem a margem) e o vetor que
aponta para jusante. Uma trilha é contada quando cruza a linha; o sentido do
cruzamento (jusante = +1, montante = −1) vem do sinal da distância assinada
dos pontos da trilha à linha. Trilhas que cruzam e voltam (inversão da maré)
contam pelo saldo. A classe da trilha é o voto das detecções ponderado pela
confiança.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def classe_da_trilha(cls: np.ndarray, conf: np.ndarray, n_classes: int = 3) -> tuple[int, float]:
    votos = np.bincount(cls, weights=conf, minlength=n_classes)
    c = int(votos.argmax())
    return c, float(votos[c] / max(1e-9, votos.sum()))


def dentro_poligono(x: np.ndarray, y: np.ndarray, poligono) -> np.ndarray:
    if poligono is None:
        return np.ones(len(x), bool)
    import matplotlib.path as mpath
    return mpath.Path(np.asarray(poligono, float)).contains_points(np.stack([x, y], 1))


def distancia_assinada(x, y, linha, jusante) -> np.ndarray:
    """Distância dos pontos à reta da linha, positiva do lado de jusante."""
    (ax, ay), (bx, by) = linha
    n = np.array([-(by - ay), bx - ax], float)
    n /= np.linalg.norm(n)
    if np.dot(n, jusante) < 0:
        n = -n
    return (np.asarray(x) - ax) * n[0] + (np.asarray(y) - ay) * n[1]


def velocidade_eixo(t, x, y, eixo) -> float:
    """Velocidade ao longo do eixo (px/s) por regressão de Theil–Sen."""
    if len(t) < 2:
        return np.nan
    s = np.asarray(x) * eixo[0] + np.asarray(y) * eixo[1]
    from scipy.stats import theilslopes
    return float(theilslopes(s, t)[0])


def resumir(trilhas: list[dict], geom: dict | None, t0_arquivo=None, n_classes: int = 3) -> pd.DataFrame:
    """Uma linha por trilha, com cruzamento, sentido, classe e estatísticas."""
    linhas = []
    jus = np.asarray(geom["jusante"], float) if geom else np.array([1.0, 0.0])
    jus = jus / np.linalg.norm(jus)
    for tr in trilhas:
        t, x, y = tr["t"], tr["cx"], tr["cy"]
        agua = dentro_poligono(x, y, geom.get("agua") if geom else None)
        c, pureza = classe_da_trilha(tr["cls"], tr["conf"], n_classes)
        cruz, t_cruz = 0, np.nan
        if geom and geom.get("linha") is not None and len(t) >= 2:
            s = distancia_assinada(x, y, geom["linha"], jus)
            sg = np.sign(s)
            nz = sg != 0
            if nz.sum() >= 2:
                sg2 = sg[nz]; tt = t[nz]
                cruz = int(np.clip((sg2[-1] - sg2[0]) / 2, -1, 1))
                mud = np.where(np.diff(sg2) != 0)[0]
                if len(mud):
                    t_cruz = float(tt[mud[0] + 1])
        linhas.append({
            "trilha": tr["id"], "t_ini": float(t[0]), "t_fim": float(t[-1]), "dur_s": float(t[-1] - t[0]),
            "n_det": len(t), "classe": c, "pureza": pureza, "conf_med": float(np.mean(tr["conf"])),
            "conf_max": float(np.max(tr["conf"])), "tam_med": float(np.median(np.sqrt(tr["w"] * tr["h"]))),
            "x_ini": float(x[0]), "y_ini": float(y[0]), "x_fim": float(x[-1]), "y_fim": float(y[-1]),
            "desloc_eixo": float((x[-1] - x[0]) * jus[0] + (y[-1] - y[0]) * jus[1]),
            "vel_eixo": velocidade_eixo(t, x, y, jus), "frac_agua": float(agua.mean()),
            "cruzamento": cruz, "t_cruz": t_cruz,
        })
    df = pd.DataFrame(linhas)
    if t0_arquivo is not None and len(df):
        df["instante_cruz"] = pd.to_datetime(t0_arquivo) + pd.to_timedelta(df.t_cruz, unit="s")
    return df


def filtrar_contaveis(df: pd.DataFrame, conf_min=0.35, n_min=3, frac_agua_min=0.6) -> pd.DataFrame:
    """Trilhas aceitas para contagem: cruzaram a linha, sobre a água, com confiança suficiente."""
    if not len(df):
        return df
    m = (df.cruzamento != 0) & (df.conf_med >= conf_min) & (df.n_det >= n_min) & (df.frac_agua >= frac_agua_min)
    return df[m]
