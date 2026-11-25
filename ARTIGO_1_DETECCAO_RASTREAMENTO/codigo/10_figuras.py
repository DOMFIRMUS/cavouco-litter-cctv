"""Figuras do Artigo 1 (cada uma só é gerada se as entradas existirem).

fig01_vistas      mosaico das vistas contáveis com a geometria e linha do tempo das vistas
fig03_deteccao    desempenho dos detectores: divisão por quadro x por vídeo; revocação por tamanho
fig04_sintetico   revocação de cruzamentos x intervalo entre quadros e x velocidade, por rastreador
fig05_validacao   contagem automática x manual (Bland–Altman) por intervalo entre quadros
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, estilo  # noqa: E402

SAI = config.ARTIGO1 / "saidas"
FIG = SAI / "figuras"
NOMES = {"deriva": "Kalman–Mahalanobis + drift prior (this study)", "kalman_sem_deriva": "Kalman–Mahalanobis, no prior",
         "centroide": "Nearest centroid", "iou_sort": "SORT (IoU)", "bytetrack": "ByteTrack (default)"}
ORDEM = ["deriva", "kalman_sem_deriva", "centroide", "iou_sort", "bytetrack"]
MESES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def fig_vistas(plt):
    """Os enquadramentos contáveis com a água, a linha de contagem e o sentido de jusante (a–d) e a linha do tempo
    dos enquadramentos ao longo do acervo, em gravações diurnas por dia (e)."""
    import cv2
    from cavouco import geometria, video
    v = pd.read_csv(config.DADOS / "vistas" / "vistas.csv", parse_dates=["inicio"])
    resumo = pd.read_csv(config.DADOS / "vistas" / "vistas_resumo.csv", parse_dates=["ini", "fim"]).set_index("vista")
    geo = geometria.carregar()
    cont = [k for k, g in sorted(geo.items()) if g.get("valida") and g.get("linha")]
    cache = FIG / "_quadros_vistas"            # um quadro por vista, extraído do vídeo bruto uma vez
    quadros = {}
    for k in cont:
        arq = cache / f"vista_{k}.jpg"
        if not arq.exists():
            inv = pd.read_csv(config.DADOS / "inventario" / "inventario.csv")
            g = v[(v.vista == k) & ~v.ir & v.inicio.dt.hour.between(9, 11)].merge(inv[["id", "caminho"]], on="id")
            if not len(g):
                continue
            r = g.loc[g.sim_vista.idxmax()]
            q = video.quadro_em(r.caminho, r.inicio.to_pydatetime(), 300)
            if q is None:
                continue
            cache.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(arq), q.imagem, [cv2.IMWRITE_JPEG_QUALITY, 92])
        quadros[k] = cv2.cvtColor(cv2.imread(str(arq)), cv2.COLOR_BGR2RGB)
    if not quadros:
        return
    fig = plt.figure(figsize=(estilo.LARGURA["toda"], 150 * estilo.MM))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.62], hspace=0.28, wspace=0.04)
    for i, k in enumerate(sorted(quadros)[:4]):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        ax.imshow(quadros[k], extent=[0, 1920, 1080, 0])
        gk = geo[k]
        if gk.get("agua"):
            a = np.array(gk["agua"] + gk["agua"][:1], float)
            ax.plot(a[:, 0], a[:, 1], color="white", lw=0.8, ls=(0, (3, 2)))
        (x0, y0), (x1, y1) = gk["linha"]
        ax.plot([x0, x1], [y0, y1], color=estilo.SERIES[3], lw=1.6)
        meio = np.array([(x0 + x1) / 2, (y0 + y1) / 2]); j = np.array(gk["jusante"], float); j /= np.linalg.norm(j)
        ax.annotate("", xy=meio + 260 * j, xytext=meio, arrowprops=dict(arrowstyle="-|>", color="#4fd1ff", lw=1.6))
        ax.set_xlim(0, 1920); ax.set_ylim(1080, 0); ax.set_xticks([]); ax.set_yticks([])
        ini, fim = resumo.loc[k, "ini"], resumo.loc[k, "fim"]
        ax.set_title(f"Framing {k}: {MESES[ini.month - 1]} {ini.year} – {MESES[fim.month - 1]} {fim.year}", fontsize=7)
        estilo.rotulo_painel(ax, "abcd"[i])
    ax = fig.add_subplot(gs[2, :])
    dias = v[~v.ir].assign(dia=v.inicio.dt.normalize()).groupby(["vista", "dia"]).size().reset_index()
    rot = {1: "Framing 1 (litter boom)", 6: "Framing 6 (wide preset)"}   # os termos do texto e da Tabela S1
    ordem = [6] + sorted(cont, reverse=True) + [1]
    for y, k in enumerate(ordem):
        d = dias[dias.vista == k].dia
        if len(d):
            ax.eventplot([d.values], lineoffsets=y, linelengths=0.7, linewidths=0.6,
                         colors=[estilo.SERIES[0] if k in cont else "#9a9a9a"])
    ax.set_yticks(range(len(ordem))); ax.set_yticklabels([rot.get(k, f"Framing {k}") for k in ordem], fontsize=6)
    ax.set_ylim(-0.6, len(ordem) - 0.4); ax.set_xlabel("Days with daytime recordings (blue: framings used for counting)")
    estilo.rotulo_painel(ax, "e")
    estilo.salvar(fig, FIG / "fig01_vistas")


def fig_sintetico(plt):
    arq = SAI / "tabelas" / "sintetico_resultados.csv"
    if not arq.exists():
        return
    d = pd.read_csv(arq)
    ref = 25.0
    fig, ax = plt.subplots(1, 3, figsize=(estilo.LARGURA["toda"], 62 * estilo.MM), sharey=True)
    a = d[(d.grade == "A") & d.costura & (d.vel == ref)]
    for i, r in enumerate(ORDEM):
        g = a[a.rastreador == r].groupby("dt").revocacao.agg(["mean", "std"])
        ax[0].errorbar(g.index, g["mean"], yerr=g["std"], marker="o", ms=3, capsize=2, lw=1.2,
                       color=estilo.SERIES[i], label=NOMES[r])
    ax[0].set_xlabel("Frame interval (s)"); ax[0].set_ylabel("Recall of line crossings")
    ax[0].set_title(f"Drift {ref:.0f} px s$^{{-1}}$, with stitching"); ax[0].set_xscale("log")
    ax[0].set_xticks([1, 2, 3, 5, 10]); ax[0].set_xticklabels(["1", "2", "3", "5", "10"])
    estilo.rotulo_painel(ax[0], "a")
    b = d[(d.grade == "A") & d.costura & (d.dt == 2)]
    for i, r in enumerate(ORDEM):
        g = b[b.rastreador == r].groupby("vel").revocacao.mean()
        ax[1].plot(g.index, g.values, marker="o", ms=3, color=estilo.SERIES[i])
    ax[1].set_xlabel("Drift speed (px s$^{-1}$)"); ax[1].set_title("Frame interval 2 s"); ax[1].set_xscale("log")
    ax[1].set_xticks([10, 25, 50, 100]); ax[1].set_xticklabels(["10", "25", "50", "100"])
    estilo.rotulo_painel(ax[1], "b")
    c = d[(d.grade == "B") & d.costura & (d.dt == 2)]
    for i, r in enumerate(ORDEM):
        g = c[c.rastreador == r].groupby("revocacao_det").revocacao.mean()
        ax[2].plot(g.index, g.values, marker="o", ms=3, color=estilo.SERIES[i])
    ax[2].set_xlabel("Detector recall"); ax[2].set_title("Frame interval 2 s"); estilo.rotulo_painel(ax[2], "c")
    for x in ax:
        x.set_ylim(-0.02, 1.02)
    fig.tight_layout()
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    estilo.salvar(fig, FIG / "fig04_sintetico")


def fig_deteccao(plt):
    arq = SAI / "tabelas" / "deteccao_metricas.csv"
    if not arq.exists():
        return
    m = pd.read_csv(arq)
    RB, PV = "yolo11n_640_roboflow_por_quadro", "yolo11n_640_por_video"

    def val(modelo, teste, unica, classe="todas"):
        r = m[(m.modelo == modelo) & (m.divisao_teste == teste) & (m.classe_unica == unica) & (m.classe == classe)]
        return r.mAP50.iat[0] if len(r) else np.nan
    if np.isnan(val(RB, "roboflow_por_quadro", False)):
        return
    # (a) cada modelo no teste da sua divisão; (b) os dois modelos nas mesmas imagens (teste comum às divisões)
    grupos = [("All three", False, "todas"), ("Plastic", False, "plastic"), ("Unidentified", False, "unidentified"),
              ("Non-plastic", False, "non-plastic"), ("Single class", True, "todas")]
    fig, ax = plt.subplots(1, 2, figsize=(estilo.LARGURA["toda"], 62 * estilo.MM), sharey=True,
                           gridspec_kw={"width_ratios": [5, 2.4]})
    x = np.arange(len(grupos)); w = 0.38
    cor_q, cor_v = estilo.SERIES[1], estilo.SERIES[0]
    for dx, mod, teste, cor, rot in ((-w / 2, RB, "roboflow_por_quadro", cor_q, "Frame-level split (leakage)"),
                                     (w / 2, PV, "por_video", cor_v, "Video-level split")):
        y = [val(mod, teste, u, c) for _, u, c in grupos]
        ax[0].bar(x + dx, y, w, color=cor, label=rot)
        for xi, yi in zip(x + dx, y):
            ax[0].text(xi, yi + 0.015, f"{yi:.2f}", ha="center", va="bottom", fontsize=5.5)
    ax[0].set_xticks(x); ax[0].set_xticklabels([g[0] for g in grupos])
    ax[0].set_ylabel("mAP50"); ax[0].set_title("Each model on the test subset of its split")
    ax[0].legend(loc="upper center", ncol=2, fontsize=6, frameon=False)
    estilo.rotulo_painel(ax[0], "a")
    x2 = np.arange(2)
    for dx, mod, cor in ((-w / 2, RB, cor_q), (w / 2, PV, cor_v)):
        y = [val(mod, "comum_quadro_video", False), val(mod, "comum_quadro_video", True)]
        ax[1].bar(x2 + dx, y, w, color=cor)
        for xi, yi in zip(x2 + dx, y):
            ax[1].text(xi, yi + 0.015, f"{yi:.2f}", ha="center", va="bottom", fontsize=5.5)
    n_img = len(list((config.TRABALHO / "dataset_proshea" / "teste_comum_quadro_video" / "test" / "images").glob("*")))
    ax[1].set_xticks(x2); ax[1].set_xticklabels(["All three", "Single class"])
    ax[1].set_title(f"Same {n_img} test images"); estilo.rotulo_painel(ax[1], "b")
    for a in ax:
        a.set_ylim(0, 1.2); a.set_yticks(np.arange(0, 1.01, 0.2))
    estilo.salvar(fig, FIG / "fig03_deteccao")


def fig_validacao(plt):
    arq = SAI / "tabelas" / "validacao_comparacao.csv"
    if not arq.exists():
        return
    c = pd.read_csv(arq)
    c = c[c.costura]
    fig, ax = plt.subplots(figsize=(estilo.LARGURA["uma"], 60 * estilo.MM))
    for i, r in enumerate(ORDEM):
        g = c[c.rastreador == r].sort_values("passo_s")
        ax.plot(g.passo_s, g.revocacao, marker="o", ms=3, color=estilo.SERIES[i], label=NOMES[r])
    ax.set_xlabel("Frame interval (s)"); ax.set_ylabel("Recall vs manual crossings"); ax.legend(fontsize=6)
    estilo.salvar(fig, FIG / "fig05_validacao")


def main():
    estilo.configurar()
    import matplotlib.pyplot as plt
    for f in (fig_vistas, fig_sintetico, fig_deteccao, fig_validacao):
        f(plt)
        print(f.__name__, "ok")


if __name__ == "__main__":
    main()
