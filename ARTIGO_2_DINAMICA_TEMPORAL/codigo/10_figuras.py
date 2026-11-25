"""Figuras do Artigo 2 (PDF + PNG 600 dpi em saidas/figuras), a partir das saídas de 01, 03–06.

Numeradas na ordem em que o texto as cita (03/11/2026):
fig01_serie    taxa diária de cruzamentos (jusante e montante) por hora observada; chuva diária do ECMWF IFS pelo
               Open-Meteo (dia inteiro; colunas era5, mas não é a reanálise ERA5) e horas observadas
fig02_mare     (a) efeito parcial da fase da M2 na taxa (modelo NB2); (b) velocidade das trilhas de lixo x horas após
               a preamar (até 24/11/2026 era a deriva do fluxo óptico; ver 01b_validar_deriva.py)
fig03_ciclos   (a) efeito parcial da hora do dia; (b) razões de taxa dos termos do modelo (jusante, todas as classes)
fig04_eventos  (a) resposta composta da taxa em torno do início dos eventos de chuva, com IC de 95 % (bootstrap dos
               eventos); (b) razões de taxa da chuva por faixa de defasagem (modelo de defasagens distribuídas)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, estilo  # noqa: E402

SAI = config.ARTIGO2 / "saidas"
TAB = SAI / "tabelas"
FIG = SAI / "figuras"


def fig_serie(plt):
    s = pd.read_parquet(config.DADOS / "series" / "serie_10min_analise.parquet")
    s["bin"] = pd.to_datetime(s.bin)
    d = s.set_index("bin").resample("D").agg({"n_total_jus": "sum", "n_total_mon": "sum", "esforco_min": "sum"})
    h = d.esforco_min / 60
    ok = h >= 2
    # chuva do dia inteiro (a série só tem as janelas observadas, de dia)
    era = pd.read_csv(config.DADOS / "externos" / "era5_openmeteo_horario.csv", parse_dates=["inicio_hora"])
    chuva = era.set_index("inicio_hora").chuva_era5_mm.resample("D").sum()
    chuva = chuva[(chuva.index >= d.index.min()) & (chuva.index <= d.index.max())]
    fig, ax = plt.subplots(2, 1, figsize=(estilo.LARGURA["toda"], 95 * estilo.MM), sharex=True,
                           gridspec_kw={"height_ratios": [2.2, 1]})
    ax[0].plot(d.index[ok], (d.n_total_jus / h)[ok], ".", ms=2.5, color=estilo.COR_SENTIDO["jusante"], label="downstream")
    ax[0].plot(d.index[ok], (d.n_total_mon / h)[ok], ".", ms=2.5, color=estilo.COR_SENTIDO["montante"], label="upstream")
    ax[0].set_ylabel("Crossings per observed hour"); ax[0].legend(frameon=False, loc="upper left", markerscale=2)
    estilo.rotulo_painel(ax[0], "a")
    # rótulos: a série é a do ECMWF IFS pelo Open-Meteo, não a ERA5 (externos.era5_openmeteo; 19/11/2026)
    ax[1].bar(chuva.index, chuva.values, width=1.0, color=estilo.SERIES[0], alpha=0.8, label="IFS rainfall (Open-Meteo)")
    ax[1].set_ylabel("IFS rainfall (mm d$^{-1}$)")
    a2 = ax[1].twinx(); a2.plot(d.index, h, color=estilo.APAGADO, lw=0.6); a2.set_ylabel("Observed hours", color=estilo.APAGADO)
    estilo.rotulo_painel(ax[1], "b")
    fig.tight_layout(); estilo.salvar(fig, FIG / "fig01_serie"); plt.close(fig)


def fig_eventos(plt):
    arq = TAB / "resposta_eventos.csv"
    if not arq.exists():
        return
    def ler(p):
        try:
            return pd.read_csv(p)
        except (FileNotFoundError, pd.errors.EmptyDataError):     # nenhum evento observado (série curta)
            return pd.DataFrame()
    r = ler(arq)
    fig, ax = plt.subplots(1, 2, figsize=(estilo.LARGURA["toda"], 62 * estilo.MM))
    if len(r) and "rel_h" in r:
        x = r.rel_h + 0.5                                   # centro de cada hora
        ax[0].fill_between(x, r.ic_inf, r.ic_sup, color=estilo.SERIES[0], alpha=0.2, lw=0)
        ax[0].plot(x, r.taxa_h, "-o", ms=2.5, color=estilo.SERIES[0])
        antes = r[r.rel_h < 0]
        ax[0].axhline(antes.itens.sum() / antes.esforco_h.sum(), color=estilo.APAGADO, lw=0.6, ls=":")
        ax[0].axvline(0, color=estilo.APAGADO, lw=0.6, ls="--")
        ax[0].set_ylim(0, None)
    ax[0].set_xlabel("Hours from the start of rain"); ax[0].set_ylabel("Downstream crossings per hour")
    estilo.rotulo_painel(ax[0], "a")
    # tempo de resposta: razões de taxa da chuva em cada faixa de horas antes da janela (defasagens distribuídas)
    arq = TAB / "modelo_jus_total_defasagens.csv"
    if arq.exists():
        d = pd.read_csv(arq, index_col=0)
        faixas = [("era5_0_1h", "0–1"), ("era5_1_3h", "1–3"), ("era5_3_6h", "3–6"), ("era5_6_24h", "6–24"),
                  ("era5_24_72h", "24–72")]
        linhas = [(rot, d.loc[f"np.log1p({c})"]) for c, rot in faixas if f"np.log1p({c})" in d.index]
        xs = np.arange(len(linhas))
        rr = np.array([l.RR for _, l in linhas])
        err = np.array([[l.RR - l.ic_inf for _, l in linhas], [l.ic_sup - l.RR for _, l in linhas]])
        ax[1].errorbar(xs, rr, yerr=err, fmt="o", ms=3.5, color=estilo.SERIES[0], capsize=2, lw=0.8)
        ax[1].axhline(1, color=estilo.APAGADO, lw=0.6, ls="--")
        ax[1].set_xticks(xs, [rot for rot, _ in linhas])
        _eixo_log_simples(ax[1].yaxis)
    ax[1].set_xlabel("Rainfall window (hours before the count)"); ax[1].set_ylabel("Rate ratio per log(1 + mm)")
    estilo.rotulo_painel(ax[1], "b")
    fig.tight_layout(); estilo.salvar(fig, FIG / "fig04_eventos"); plt.close(fig)


def _eixo_log_simples(eixo, marcas=(0.25, 0.5, 1, 2, 4, 8)):
    """Escala log com marcas em números simples (0.5, 1, 2...), sem notação científica."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    eixo.axes.set_xscale("log") if eixo.axis_name == "x" else eixo.axes.set_yscale("log")
    eixo.set_major_locator(FixedLocator(list(marcas)))
    eixo.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    eixo.set_minor_locator(NullLocator())


def fig_mare(plt):
    fig, ax = plt.subplots(1, 2, figsize=(estilo.LARGURA["toda"], 62 * estilo.MM))
    arq = TAB / "efeitos_jus_total_fase_m2.csv"
    if arq.exists():
        d = pd.read_csv(arq); x = d.fase_m2 / (2 * np.pi) * 12.42
        ax[0].plot(x, d.taxa_h, color=estilo.SERIES[0])
        if d.ic_inf.notna().any():
            ax[0].fill_between(x, d.ic_inf, d.ic_sup, color=estilo.SERIES[0], alpha=0.2, lw=0)
            ax[0].set_ylim(0, min(d.ic_sup.max(), 4 * d.taxa_h.max()))
    ax[0].set_xlabel("Hours after predicted high water"); ax[0].set_ylabel("Downstream crossings per hour")
    estilo.rotulo_painel(ax[0], "a")
    # (b) velocidade das trilhas de lixo por fase da maré (01b_validar_deriva.py); desde 24/11/2026 no lugar da deriva
    # do fluxo óptico, que não acompanhou a velocidade das trilhas nas mesmas janelas
    arq = TAB / "deriva_trilhas_por_fase.csv"
    if arq.exists():
        d = pd.read_csv(arq)
        for i, (v, g) in enumerate(d.groupby("vista")):
            ax[1].plot(g.horas_apos_preamar, g.trilhas_mov_mediana, "-o", ms=2.5, color=estilo.SERIES[i], label=f"framing {v}")
        ax[1].axhline(0, color=estilo.APAGADO, lw=0.6)
        ax[1].set_ylim(bottom=min(0, ax[1].get_ylim()[0]))
        ax[1].legend(frameon=False, ncol=2)
    ax[1].set_xlabel("Hours after predicted high water"); ax[1].set_ylabel("Litter velocity downstream (px s$^{-1}$)")
    estilo.rotulo_painel(ax[1], "b")
    fig.tight_layout(); estilo.salvar(fig, FIG / "fig02_mare"); plt.close(fig)


def fig_ciclos(plt):
    fig, ax = plt.subplots(1, 2, figsize=(estilo.LARGURA["toda"], 62 * estilo.MM))
    arq = TAB / "efeitos_jus_total_hora.csv"
    if arq.exists():
        d = pd.read_csv(arq)
        ax[0].plot(d.hora, d.taxa_h, color=estilo.SERIES[0])
        if d.ic_inf.notna().any():
            ax[0].fill_between(d.hora, d.ic_inf, d.ic_sup, color=estilo.SERIES[0], alpha=0.2, lw=0)
            ax[0].set_ylim(0, min(d.ic_sup.max(), 4 * d.taxa_h.max()))
    ax[0].set_xlabel("Local time (h)"); ax[0].set_ylabel("Downstream crossings per hour")
    estilo.rotulo_painel(ax[0], "a")
    arq = TAB / "modelo_jus_total.csv"
    if arq.exists():
        m = pd.read_csv(arq, index_col=0)
        # termos de uma variável só, de cima para baixo (os harmônicos e as vistas ficam na Tabela S)
        rot = {"np.log1p(era5_3h)": "Rain, previous 3 h", "np.log1p(era5_72h)": "Rain, previous 72 h",
               "np.log1p(era5_dias_secos)": "Antecedent dry period", "mare_dhdt_m_h": "Tide rate (per 0.1 m h$^{-1}$)",
               "C(chuvosa)[T.True]": "Rainy season", "C(fim_semana_feriado)[T.True]": "Weekend or holiday",
               "z_brilho": "Image brightness", "z_saturada": "Specular glare"}
        m = m.loc[[t for t in rot if t in m.index]]
        if "mare_dhdt_m_h" in m.index:              # por 0,1 m/h, como na Tabela 1 (resultados_artigo2.POR_DHDT)
            m.loc["mare_dhdt_m_h", ["RR", "ic_inf", "ic_sup"]] = m.loc["mare_dhdt_m_h", ["RR", "ic_inf", "ic_sup"]] ** 0.1
        y = np.arange(len(m))[::-1]
        ax[1].errorbar(m.RR, y, xerr=[m.RR - m.ic_inf, m.ic_sup - m.RR], fmt="o", ms=3, color=estilo.SERIES[0],
                       ecolor=estilo.APAGADO, capsize=2)
        ax[1].axvline(1, color=estilo.TINTA, lw=0.6, ls="--")
        ax[1].set_yticks(y); ax[1].set_yticklabels([rot[t] for t in m.index], fontsize=6.5)
        _eixo_log_simples(ax[1].xaxis, marcas=(0.25, 0.5, 1, 2, 4))
        ax[1].set_xlabel("Rate ratio (95 % CI)")
    estilo.rotulo_painel(ax[1], "b")
    fig.tight_layout(); estilo.salvar(fig, FIG / "fig03_ciclos"); plt.close(fig)


def fig_resumo_grafico(plt):
    """Resumo gráfico (obrigatório na Environmental Pollution): câmera e contagem; pulso de chuva; maré e estação.
    13 x 5 cm a 300 dpi ou mais; números lidos de resultados_artigo2_texto.json."""
    import json
    from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
    t = json.loads((SAI / "resultados_artigo2_texto.json").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(13 / 2.54 * 1.6, 5 / 2.54 * 1.6))
    gs = fig.add_gridspec(1, 3, wspace=0.45, left=0.03, right=0.985, top=0.84, bottom=0.30)
    nota = dict(ha="center", va="top", fontsize=7.5, color=estilo.TINTA)
    # (1) a câmera e a linha de contagem
    a = fig.add_subplot(gs[0]); a.set_xlim(0, 10); a.set_ylim(0, 6); a.axis("off")
    a.add_patch(Polygon([[0.3, 0.6], [9.7, 2.0], [9.7, 4.6], [0.3, 3.2]], closed=True, color=estilo.SERIES[0], alpha=0.25, lw=0))
    a.plot([5.6, 4.4], [0.9, 4.9], color=estilo.SERIES[3], lw=2.2)
    a.add_patch(FancyArrowPatch((8.2, 3.3), (2.0, 2.2), arrowstyle="-|>", mutation_scale=12, color=estilo.SERIES[0], lw=1.4))
    a.text(8.6, 1.7, "downstream", fontsize=6.5, color=estilo.SERIES[0], rotation=8)
    for x, y in ((7.2, 3.2), (6.4, 2.5), (3.0, 2.3)):
        a.add_patch(Rectangle((x, y), 0.35, 0.25, color=estilo.SERIES[1]))
    a.add_patch(Rectangle((0.4, 4.7), 1.2, 0.7, color=estilo.TINTA2)); a.plot([1.6, 2.1], [5.05, 4.75], color=estilo.TINTA2, lw=2)
    a.text(4.6, 5.25, "counting line", fontsize=6.5, color=estilo.SERIES[3])
    a.set_title("Existing security camera, 1 frame s$^{-1}$", fontsize=8.5)
    a.text(0.5, -0.06, f"{t['n_horas_analise']} h of daylight video,\n{t['n_cruz_jus']} downstream crossings",
           transform=a.transAxes, **nota)
    # (2) resposta à chuva: taxa composta em média móvel centrada de 3 h (itens e esforço somados em 3 h), cada hora no
    # seu centro; o máximo cai em 13,5 h, como comp_pico_h (média móvel das taxas horárias, 05_eventos_fluxos.py)
    b = fig.add_subplot(gs[1])
    r = pd.read_csv(TAB / "resposta_eventos.csv")
    x = r.rel_h + 0.5
    suave = (r.itens.rolling(3, center=True, min_periods=1).sum() / r.esforco_h.rolling(3, center=True, min_periods=1).sum())
    antes = r[r.rel_h < 0]
    b.axhline(antes.itens.sum() / antes.esforco_h.sum(), color=estilo.APAGADO, lw=0.7, ls=":")
    b.plot(x, suave, color=estilo.SERIES[0], lw=1.6)
    b.axvline(0, color=estilo.APAGADO, lw=0.6, ls="--")
    b.set_ylim(0, None); b.set_xlabel("Hours from the start of rain", fontsize=7)
    b.set_ylabel("Crossings per hour (3-h mean)", fontsize=7)
    # sem "pulsos" nem defasagem por evento (A2-conf-02): o texto só sustenta a razão das 12 h depois do início
    b.set_title("Litter rises after rain", fontsize=8.5)
    b.text(0.5, -0.30, f"×{t['comp_razao']} in the 12 h after rain begins\n(3-h running mean, {t['comp_n']} events)",
           transform=b.transAxes, **nota)
    # (3) maré: ciclo ajustado quase plano
    c = fig.add_subplot(gs[2])
    d = pd.read_csv(TAB / "efeitos_jus_total_fase_m2.csv"); xm = d.fase_m2 / (2 * np.pi) * 12.42
    c.fill_between(xm, d.ic_inf, d.ic_sup, color=estilo.SERIES[2], alpha=0.2, lw=0)
    c.plot(xm, d.taxa_h, color=estilo.SERIES[2], lw=1.6)
    c.set_ylim(0, max(d.ic_sup.max(), 2 * d.taxa_h.max())); c.set_xticks([0, 3, 6, 9, 12])
    # preamar prevista para o porto (UHSLC 712), como na Fig. 2 (A2-conf-10)
    c.set_xlabel("Hours after predicted high water (port)", fontsize=7); c.set_ylabel("Crossings per hour", fontsize=7)
    c.set_title("No detectable tidal effect", fontsize=8.5)
    c.text(0.5, -0.30, f"{t['frac_mon']} of crossings upstream; no rainy-season\nexcess within a camera framing",
           transform=c.transAxes, **nota)
    estilo.salvar(fig, FIG / "resumo_grafico"); plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    estilo.configurar()
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (fig_serie, fig_eventos, fig_mare, fig_ciclos, fig_resumo_grafico):
        try:
            f(plt)
            print("ok", f.__name__)
        except Exception as e:      # uma figura com problema não impede as demais
            print("ERRO", f.__name__, repr(e)[:200])


if __name__ == "__main__":
    main()
