"""Sequências sintéticas de detecções para avaliar rastreamento e contagem.

Gera objetos que atravessam o quadro levados por uma deriva superficial
(velocidade média + variação entre objetos + passeio aleatório), observados a
intervalos de ``dt`` segundos por um "detector" com revocação, ruído de
posição e falsos positivos controlados. Como a verdade é conhecida, mede-se
o erro de contagem na linha, a precisão/revocação dos eventos de cruzamento e
a fragmentação das trilhas, isolando o efeito da taxa de quadros e do
rastreador — algo que vídeos reais anotados não permitem variar.

Os parâmetros padrão (tamanhos, velocidades) são substituídos pelos valores
medidos no acervo (``ARTIGO_1/codigo/05_avaliar_rastreamento_sintetico.py``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Cenario:
    duracao_s: float = 1800.0
    taxa_chegada: float = 1 / 60.0          # objetos por segundo
    vel_media: tuple = (-25.0, 12.0)        # px/s (deriva média)
    vel_desvio: float = 6.0                 # desvio entre objetos (px/s)
    passeio: float = 2.0                    # desvio do passeio aleatório da velocidade (px/s por √s)
    tam_mediana: float = 60.0               # √(área) da caixa (px)
    tam_sigma_log: float = 0.45
    revocacao: float = 0.85
    ruido_rel: float = 0.10                 # desvio da posição detectada / tamanho
    fp_por_quadro: float = 0.3
    conf_vp: tuple = (6.0, 2.5)             # Beta para a confiança dos verdadeiros
    conf_fp: tuple = (2.0, 5.0)             # Beta para a dos falsos positivos
    largura: int = 1920
    altura: int = 1080


def _entrada(rng, c: Cenario, v):
    """Ponto de entrada na borda de onde a deriva vem."""
    W, H = c.largura, c.altura
    if abs(v[0]) * H > abs(v[1]) * W:      # predominância horizontal
        x = W + 20 if v[0] < 0 else -20
        return np.array([x, rng.uniform(0.1 * H, 0.9 * H)])
    y = H + 20 if v[1] < 0 else -20
    return np.array([rng.uniform(0.1 * W, 0.9 * W), y])


def gerar(c: Cenario, semente: int = 0, passo_sim: float = 0.5):
    """Trajetórias verdadeiras: dict id -> (t, x, y, tamanho)."""
    rng = np.random.default_rng(semente)
    n = rng.poisson(c.taxa_chegada * c.duracao_s)
    t_ent = np.sort(rng.uniform(0, c.duracao_s, n))
    verdade = {}
    vm = np.asarray(c.vel_media, float)
    for i, t0 in enumerate(t_ent):
        v = vm + rng.normal(0, c.vel_desvio, 2)
        p = _entrada(rng, c, v)
        tam = float(np.exp(np.log(c.tam_mediana) + rng.normal(0, c.tam_sigma_log)))
        ts, xs, ys = [], [], []
        t = t0
        while t <= c.duracao_s + 600:
            ts.append(t); xs.append(p[0]); ys.append(p[1])
            v = v + rng.normal(0, c.passeio * np.sqrt(passo_sim), 2)
            p = p + v * passo_sim
            t += passo_sim
            if not (-60 <= p[0] <= c.largura + 60 and -60 <= p[1] <= c.altura + 60):
                break
        verdade[i] = (np.array(ts), np.array(xs), np.array(ys), tam)
    return verdade


def observar(verdade: dict, c: Cenario, dt: float, semente: int = 1, fase: float = 0.0):
    """Detecções nos instantes fase, fase+dt, ... -> lista de (t, array (N, 6)) e mapa det->objeto."""
    rng = np.random.default_rng(semente)
    instantes = np.arange(fase, c.duracao_s, dt)
    saida = []
    for t in instantes:
        dets = []
        for oid, (ts, xs, ys, tam) in verdade.items():
            if t < ts[0] or t > ts[-1]:
                continue
            x = np.interp(t, ts, xs); y = np.interp(t, ts, ys)
            if not (0 <= x <= c.largura and 0 <= y <= c.altura):
                continue
            if rng.random() > c.revocacao:
                continue
            s = c.ruido_rel * tam
            x += rng.normal(0, s); y += rng.normal(0, s)
            w = tam * np.exp(rng.normal(0, 0.1)); h = tam * np.exp(rng.normal(0, 0.1))
            conf = rng.beta(*c.conf_vp)
            dets.append([x - w / 2, y - h / 2, x + w / 2, y + h / 2, conf, 1, oid])
        for _ in range(rng.poisson(c.fp_por_quadro)):
            x, y = rng.uniform(0, c.largura), rng.uniform(0, c.altura)
            tam = float(np.exp(np.log(c.tam_mediana) + rng.normal(0, c.tam_sigma_log)))
            dets.append([x - tam / 2, y - tam / 2, x + tam / 2, y + tam / 2, rng.beta(*c.conf_fp), 1, -1])
        a = np.array(dets, np.float32).reshape(-1, 7)
        saida.append((float(t), a))
    return saida


def cruzamentos_verdadeiros(verdade: dict, linha, jusante, t_max: float, largura=1920, altura=1080,
                            margem: float = 0.0):
    """(objeto, instante, sentido) dos cruzamentos verdadeiros da linha até t_max.

    Só valem cruzamentos dentro do quadro visível (afastados ``margem`` px da
    borda): a linha de contagem real vai de margem a margem do canal, dentro
    da imagem.
    """
    from .contagem import distancia_assinada
    ev = []
    for oid, (ts, xs, ys, _) in verdade.items():
        s = distancia_assinada(xs, ys, linha, np.asarray(jusante, float))
        sg = np.sign(s)
        m = np.where(np.diff(sg) != 0)[0]
        if len(m) and sg[0] != 0 and sg[-1] != 0 and sg[0] != sg[-1]:
            i = m[0] + 1
            t = float(ts[i])
            dentro = margem <= xs[i] <= largura - margem and margem <= ys[i] <= altura - margem
            if t <= t_max and dentro:
                ev.append((oid, t, int(np.sign(sg[-1] - sg[0]))))
    return ev


def avaliar_contagem(trilhas_resumo, eventos_verdade, janela_s: float = 30.0):
    """Precisão, revocação e erro relativo de contagem dos cruzamentos.

    Um cruzamento estimado casa com um verdadeiro de mesmo sentido se os
    instantes diferirem até ``janela_s`` (casamento guloso por ordem de tempo).
    """
    est = [(float(r.t_cruz), int(r.cruzamento)) for r in trilhas_resumo.itertuples() if r.cruzamento != 0
           and np.isfinite(r.t_cruz)] if len(trilhas_resumo) else []
    ver = sorted([(t, s) for _, t, s in eventos_verdade])
    usados = set(); vp = 0
    for t, s in sorted(est):
        cand = [j for j, (tv, sv) in enumerate(ver) if j not in usados and sv == s and abs(tv - t) <= janela_s]
        if cand:
            j = min(cand, key=lambda j: abs(ver[j][0] - t)); usados.add(j); vp += 1
    n_est, n_ver = len(est), len(ver)
    return {"n_verdade": n_ver, "n_estimado": n_est, "vp": vp,
            "precisao": vp / n_est if n_est else np.nan, "revocacao": vp / n_ver if n_ver else np.nan,
            "erro_contagem_rel": (n_est - n_ver) / n_ver if n_ver else np.nan}
