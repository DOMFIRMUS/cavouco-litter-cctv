"""Deriva superficial do fluxo óptico x velocidade das trilhas de lixo, e velocidade do lixo pela fase da maré (Artigo 2).

O fluxo óptico de ``01_deriva_mare.py`` é a mediana do deslocamento dos pontos que se movem no QUADRO INTEIRO
(não só na água): mede detritos, espuma e folhas levados pela corrente, mas também ondulação do vento, reflexos e o
que se move nas margens. As trilhas de lixo (``cavouco.series`` -> TRABALHO/trilhas) andam com a água e não dependem
do fluxo óptico (o rastreador inicia cada trilha com a velocidade mediana das trilhas confirmadas no minuto
anterior). Aqui as duas medidas são comparadas nas mesmas janelas de 10 min de cada enquadramento de contagem:

- trilhas aceitas como na contagem (confiança média >= 0,35, >= 3 detecções, >= 60 % dos pontos sobre a água) e
  com duração >= 4 s, cruzando ou não a linha; velocidade ao longo do sentido de jusante (Theil–Sen, px/s no quadro
  1920x1080, coluna ``vel_eixo`` do resumo por trilha). Trilha parada: |v| <= 2 px/s (itens presos na margem ou na
  vegetação, detecções fixas); em movimento: |v| > 2 px/s; para montante: v < -2 px/s;
- deriva: mediana de 10 min do fluxo óptico (``deriva_10min.parquet``), com o sinal dado pelo vetor de jusante
  confirmado de cada vista (geometria_vistas.yaml), e não pelo sinal da própria deriva;
- por janela: classes (montante < -2, quase parada, jusante > 2 px/s) da deriva x mediana de todas as trilhas
  (janelas com >= 3 trilhas); correlação de Spearman entre a deriva e a mediana das trilhas em movimento (janelas com
  >= 3 delas);
- pela fase da maré (horas após a preamar prevista, 12 bins de M2/12 cobrindo o ciclo inteiro): mediana das trilhas
  em movimento (Fig. 2b), frações de trilhas paradas e para montante, e mediana da deriva; e testes da fase (seno e
  cosseno da fase da M2, Wald conjunto com erros agrupados por dia) da velocidade das trilhas em movimento (MQO) e das
  frações paradas e para montante (logística), por vista.

Saídas: saidas/tabelas/deriva_vs_trilhas_10min.parquet, saidas/tabelas/deriva_trilhas_por_fase.csv,
saidas/deriva_validacao.json, saidas/figuras/figS_deriva_trilhas.(png|pdf)
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, theilslopes

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, estilo, geometria, util  # noqa: E402

SAIDAS = config.ARTIGO2 / "saidas"
LIMIAR = 2.0                                  # px/s: o mesmo de 01_deriva_mare (quase parada entre -2 e 2)
MIN_JANELA = 3                                # trilhas por janela de 10 min
MIN_BIN = 20                                  # trilhas por bin da fase da maré
M2_H = 12.4206012                             # período da M2 (h)
N_BINS = 12                                   # bins de M2/12 (~1,04 h) cobrindo o ciclo inteiro, de 0 a M2_H
INVERSAO = datetime(2026, 11, 2, 16, 0)       # sentido de jusante das vistas 2 e 5 invertido nesta data
# arquivos de trilhas gravados antes da inversão (sinal antigo de vel_eixo); a lista explícita vale também para quem
# extrair trilhas.zip sem preservar as datas de modificação
ANTIGOS = {"20240724160000_20240724163001.parquet"}
COLS = ["id", "vista", "t_ini", "t_fim", "dur_s", "n_det", "conf_med", "frac_agua", "vel_eixo", "cruzamento"]


def classe(v):
    return np.where(v < -LIMIAR, "upstream", np.where(v > LIMIAR, "downstream", "still"))


def ler_trilhas(pasta: Path):
    """Resumo por trilha de todas as gravações; ignora (e conta) arquivos anteriores à inversão do sentido."""
    partes, antigos = [], []
    for mes in sorted(util.tentar(os.listdir, pasta)):
        for nome in sorted(util.tentar(os.listdir, pasta / mes)):
            p = pasta / mes / nome
            if nome in ANTIGOS or datetime.fromtimestamp(util.tentar(os.stat, p).st_mtime) < INVERSAO:
                antigos.append(nome)
                continue
            t = util.tentar(pd.read_parquet, p, columns=COLS)
            if len(t):
                partes.append(t)
    return pd.concat(partes, ignore_index=True), antigos


def teste_fase(df: pd.DataFrame, y: str, modelo: str) -> dict:
    """y ~ sen + cos da fase da M2 (0 na preamar prevista), com erros-padrão agrupados por dia; Wald conjunto dos dois
    termos, amplitude (px/s no MQO; log-chance na logística) e hora do máximo ajustado após a preamar."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    df = df.dropna(subset=["h_desde_preamar", y]).copy()
    if len(df) < 50 or df[y].nunique() < 2:
        return {"n": int(len(df))}
    fase = 2 * np.pi * df.h_desde_preamar / M2_H
    df["s"], df["c"] = np.sin(fase), np.cos(fase)
    grupos = pd.factorize(df.instante.dt.date)[0]
    if modelo == "mqo":
        m = smf.ols(f"{y} ~ s + c", data=df).fit(cov_type="cluster", cov_kwds={"groups": grupos})
    else:
        m = smf.glm(f"{y} ~ s + c", data=df, family=sm.families.Binomial()).fit(cov_type="cluster",
                                                                               cov_kwds={"groups": grupos})
    w = m.wald_test("s = 0, c = 0", scalar=True)
    return {"n": int(len(df)), "n_dias": int(len(set(grupos))), "p": float(w.pvalue),
            "amplitude": float(np.hypot(m.params["s"], m.params["c"])),
            "h_max": float((np.arctan2(m.params["s"], m.params["c"]) % (2 * np.pi)) * M2_H / (2 * np.pi)),
            "media": float(df[y].mean())}


def metricas(w: pd.DataFrame) -> dict:
    """w: janelas com a deriva (v_of), a mediana de todas as trilhas (v_tr, n_tr) e das em movimento (v_mov, n_mov)."""
    wa = w[w.n_tr >= MIN_JANELA]
    wm = w[w.n_mov >= MIN_JANELA]
    out = {"n_janelas": int(len(wa)), "n_trilhas": int(wa.n_tr.sum()), "n_janelas_mov": int(len(wm))}
    if len(wa) >= 10:
        co, ct = classe(wa.v_of.to_numpy()), classe(wa.v_tr.to_numpy())
        tab = pd.crosstab(pd.Series(co, name="optical_flow"), pd.Series(ct, name="tracks"))
        of_mon = wm[wm.v_of < -LIMIAR]
        out.update({
            "frac_mesmo_sinal": float((np.sign(wa.v_of) == np.sign(wa.v_tr)).mean()),
            "frac_mesma_classe": float((co == ct).mean()),
            "frac_deriva_jusante": float((co == "downstream").mean()), "frac_trilhas_jusante": float((ct == "downstream").mean()),
            "frac_deriva_montante": float((co == "upstream").mean()), "frac_trilhas_montante": float((ct == "upstream").mean()),
            "frac_deriva_parada": float((co == "still").mean()), "frac_trilhas_parada": float((ct == "still").mean()),
            "frac_trilhas_jusante_quando_deriva_parada":
                float((ct[co == "still"] == "downstream").mean()) if (co == "still").any() else None,
            "n_deriva_montante": int(len(of_mon)),
            "mediana_trilhas_mov_quando_deriva_montante": float(of_mon.v_mov.median()) if len(of_mon) else None,
            "tabela_classes": {f"{a}|{b}": int(tab.loc[a, b]) for a in tab.index for b in tab.columns},
        })
    if len(wm) >= 10:
        rho, p = spearmanr(wm.v_of, wm.v_mov)
        rho_a, p_a = spearmanr(wa.v_of, wa.v_tr) if len(wa) >= 10 else (np.nan, np.nan)
        out.update({
            "spearman_rho": float(rho), "spearman_p": float(p),
            "spearman_rho_todas": float(rho_a), "spearman_p_todas": float(p_a),
            "theil_sen_inclinacao_trilhas_sobre_deriva": float(theilslopes(wm.v_mov, wm.v_of)[0]),
            "mediana_deriva": float(wm.v_of.median()), "mediana_trilhas_mov": float(wm.v_mov.median()),
            "razao_medianas": float(wm.v_mov.median() / wm.v_of.median()) if wm.v_of.median() > 0 else None,
        })
    return out


def main():
    util.baixar_prioridade()
    geo = geometria.carregar()
    vistas = [v for v in (2, 3, 4, 5) if geo.get(v, {}).get("valida")]
    sinal = {v: float(np.sign(np.dot(np.asarray(geo[v]["eixo"], float), np.asarray(geo[v]["jusante"], float))))
             for v in vistas}
    d = pd.read_parquet(SAIDAS / "tabelas" / "deriva_10min.parquet")
    d = d[d.vista.isin(vistas)].copy()
    d["v_of"] = d.v_eixo * d.vista.map(sinal)                 # positivo para jusante
    tr, antigos = ler_trilhas(config.TRABALHO / "trilhas")
    n_bruto = len(tr)
    tr = tr[tr.vista.isin(vistas)]
    ok = (tr.conf_med >= 0.35) & (tr.n_det >= 3) & (tr.frac_agua >= 0.6) & (tr.dur_s >= 4) & np.isfinite(tr.vel_eixo)
    tr = tr[ok].copy()
    tr["instante"] = (pd.to_datetime(tr.id.str[:14], format="%Y%m%d%H%M%S")
                      + pd.to_timedelta((tr.t_ini + tr.t_fim) / 2, unit="s"))
    tr["bin"] = tr.instante.dt.floor("10min")
    tr["mov"] = tr.vel_eixo.abs() > LIMIAR
    mare = pd.read_csv(config.DADOS / "externos" / "mare_prevista_recife_10min.csv", parse_dates=["instante"])
    tr = tr.merge(mare[["instante", "h_desde_preamar"]].rename(columns={"instante": "bin"}), on="bin", how="left")
    todas = tr.groupby(["vista", "bin"]).vel_eixo.agg(v_tr="median", n_tr="size")
    mov = tr[tr.mov].groupby(["vista", "bin"]).vel_eixo.agg(v_mov="median", n_mov="size")
    janelas = todas.join(mov, how="left").fillna({"n_mov": 0}).reset_index().rename(columns={"bin": "instante"})
    w = janelas.merge(d[["vista", "instante", "v_of", "h_desde_preamar"]], on=["vista", "instante"], how="inner")
    res = {"limiar_px_s": LIMIAR, "min_trilhas_por_janela": MIN_JANELA, "min_trilhas_por_bin_fase": MIN_BIN,
           "n_trilhas_lidas": int(n_bruto), "n_trilhas_aceitas": int(len(tr)),
           "arquivos_anteriores_a_inversao_ignorados": antigos,
           "sinal_eixo_para_jusante": {str(v): s for v, s in sinal.items()}, "por_vista": {}, "todas": metricas(w),
           "frac_trilhas_paradas": float((~tr.mov).mean()), "frac_trilhas_montante": float((tr.vel_eixo < -LIMIAR).mean())}
    for v in vistas:
        tv = tr[tr.vista == v]
        r = metricas(w[w.vista == v])
        r.update({"n_trilhas_vista": int(len(tv)), "mediana_trilhas_todas": float(tv.vel_eixo.median()),
                  "mediana_trilhas_mov_todas": float(tv[tv.mov].vel_eixo.median()),
                  "q25_trilhas_mov": float(tv[tv.mov].vel_eixo.quantile(0.25)),
                  "q75_trilhas_mov": float(tv[tv.mov].vel_eixo.quantile(0.75)),
                  "frac_trilhas_paradas": float((~tv.mov).mean()),
                  "frac_trilhas_montante_todas": float((tv.vel_eixo < -LIMIAR).mean()),
                  "frac_trilhas_jusante_todas": float((tv.vel_eixo > LIMIAR).mean())})
        res["por_vista"][str(v)] = r
    # composto pela fase da maré: 12 bins de M2/12 (~1,04 h) que cobrem o ciclo inteiro, da preamar prevista (h = 0,
    # incluída) até a seguinte; ciclos mais longos que a M2 (h >= 12,42) caem no último bin. (Até 25/11/2026 os bins
    # eram (0,1], ..., (11,12] e deixavam de fora h = 0 e h > 12, justamente em torno da preamar.)
    def fase_bin(h):
        return np.clip(np.floor(h / (M2_H / N_BINS)), 0, N_BINS - 1)
    centros = (np.arange(N_BINS) + 0.5) * M2_H / N_BINS
    linhas = []
    for v in vistas:
        dv = d[d.vista == v].assign(b=lambda x: fase_bin(x.h_desde_preamar))
        tv = tr[tr.vista == v].assign(b=lambda x: fase_bin(x.h_desde_preamar))
        cd = dv.groupby("b").v_of.median()
        ct = tv.groupby("b").agg(
            n=("vel_eixo", "size"), mediana=("vel_eixo", "median"),
            frac_parada=("mov", lambda x: 1 - x.mean()),
            frac_montante=("vel_eixo", lambda x: (x < -LIMIAR).mean()))
        cm = tv[tv.mov].groupby("b").vel_eixo.agg(
            mov_mediana="median", mov_q25=lambda x: x.quantile(0.25), mov_q75=lambda x: x.quantile(0.75), n_mov="size")
        for i in range(N_BINS):
            k = float(i)
            linhas.append({"vista": v, "horas_apos_preamar": float(centros[i]), "deriva_mediana": cd.get(k, np.nan),
                           "trilhas_mediana": ct["mediana"].get(k, np.nan),
                           "trilhas_mov_mediana": cm["mov_mediana"].get(k, np.nan),
                           "trilhas_mov_q25": cm["mov_q25"].get(k, np.nan), "trilhas_mov_q75": cm["mov_q75"].get(k, np.nan),
                           "trilhas_frac_parada": ct["frac_parada"].get(k, np.nan),
                           "trilhas_frac_montante": ct["frac_montante"].get(k, np.nan),
                           "n_trilhas": int(ct["n"].get(k, 0)), "n_trilhas_mov": int(cm["n_mov"].get(k, 0))})
        # testes da fase da maré (seno e cosseno da fase da M2, Wald conjunto, erros agrupados por dia): velocidade
        # das trilhas em movimento (MQO), fração de trilhas paradas e fração para montante (logística)
        res["por_vista"][str(v)].update({
            "teste_fase_velocidade": teste_fase(tv[tv.mov], "vel_eixo", "mqo"),
            "teste_fase_parada": teste_fase(tv.assign(y=(~tv.mov).astype(int)), "y", "logit"),
            "teste_fase_montante": teste_fase(tv.assign(y=(tv.vel_eixo < -LIMIAR).astype(int)), "y", "logit")})
    fase = pd.DataFrame(linhas)
    for v in vistas:
        f = fase[(fase.vista == v) & (fase.n_trilhas_mov >= MIN_BIN)].dropna(subset=["trilhas_mov_mediana"])
        if len(f) < 6:
            continue
        rho, p = spearmanr(f.deriva_mediana, f.trilhas_mov_mediana)
        i0, i1 = f.trilhas_mov_mediana.idxmin(), f.trilhas_mov_mediana.idxmax()
        res["por_vista"][str(v)].update({
            "fase_n_bins": int(len(f)), "fase_spearman_rho": float(rho), "fase_spearman_p": float(p),
            "fase_trilhas_min": float(f.trilhas_mov_mediana.min()), "fase_trilhas_max": float(f.trilhas_mov_mediana.max()),
            "fase_h_trilhas_min": float(f.loc[i0, "horas_apos_preamar"]), "fase_h_trilhas_max": float(f.loc[i1, "horas_apos_preamar"]),
            "fase_razao_max_min": float(f.trilhas_mov_mediana.max() / f.trilhas_mov_mediana.min())
            if f.trilhas_mov_mediana.min() > 0 else None,
            "fase_frac_parada_min": float(f.trilhas_frac_parada.min()), "fase_frac_parada_max": float(f.trilhas_frac_parada.max()),
            "fase_h_frac_parada_max": float(f.loc[f.trilhas_frac_parada.idxmax(), "horas_apos_preamar"]),
            "fase_frac_montante_min": float(f.trilhas_frac_montante.min()),
            "fase_frac_montante_max": float(f.trilhas_frac_montante.max()),
            "fase_h_frac_montante_max": float(f.loc[f.trilhas_frac_montante.idxmax(), "horas_apos_preamar"]),
            "fase_h_deriva_min": float(f.loc[f.deriva_mediana.idxmin(), "horas_apos_preamar"]),
            "fase_h_deriva_max": float(f.loc[f.deriva_mediana.idxmax(), "horas_apos_preamar"])})
    (SAIDAS / "tabelas").mkdir(parents=True, exist_ok=True)
    w.to_parquet(SAIDAS / "tabelas" / "deriva_vs_trilhas_10min.parquet", index=False)
    fase.to_csv(SAIDAS / "tabelas" / "deriva_trilhas_por_fase.csv", index=False)
    util.salvar_json(res, SAIDAS / "deriva_validacao.json")
    figura(w, fase, vistas, res)
    for v in vistas:
        r = res["por_vista"][str(v)]
        print(v, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items() if k != "tabela_classes"})
    print("todas", {k: (round(x, 3) if isinstance(x, float) else x) for k, x in res["todas"].items() if k != "tabela_classes"})
    print("frac paradas", round(res["frac_trilhas_paradas"], 3), "frac montante", round(res["frac_trilhas_montante"], 3))
    if antigos:
        print(f"{len(antigos)} arquivo(s) de trilhas anterior(es) à inversão do sentido ignorado(s): {antigos[:5]}")


def figura(w, fase, vistas, res):
    import matplotlib.pyplot as plt
    estilo.configurar()
    fig, ax = plt.subplots(2, len(vistas), figsize=(estilo.LARGURA["toda"], 100 * estilo.MM))
    for i, v in enumerate(vistas):
        a = ax[0, i]
        g = w[(w.vista == v) & (w.n_mov >= MIN_JANELA)]
        a.scatter(g.v_of, g.v_mov, s=3, alpha=0.35, color=estilo.SERIES[0], lw=0)
        hi = max(30, np.nanpercentile(g.v_mov, 99)) if len(g) else 30
        lo = min(-5, np.nanpercentile(g.v_of, 1)) if len(g) else -5
        a.plot([lo, hi], [lo, hi], color=estilo.APAGADO, lw=0.6, ls="--")
        a.axhline(0, color=estilo.EIXO, lw=0.5); a.axvline(0, color=estilo.EIXO, lw=0.5)
        r = res["por_vista"][str(v)]
        if "spearman_rho" in r:
            a.text(0.03, 0.97, f"ρ = {r['spearman_rho']:.2f}\nn = {r['n_janelas_mov']}", transform=a.transAxes, va="top",
                   fontsize=6.5, color=estilo.TINTA2)
        a.set_title(f"Framing {v}")
        a.set_xlabel("Optical-flow drift (px s$^{-1}$)")
        if i == 0:
            a.set_ylabel("Median velocity of moving tracks (px s$^{-1}$)")
            estilo.rotulo_painel(a, "a")
        b = ax[1, i]
        f = fase[fase.vista == v]
        b.plot(f.horas_apos_preamar, f.deriva_mediana, "-o", ms=2.5, color=estilo.SERIES[1], label="optical-flow drift")
        b.plot(f.horas_apos_preamar, f.trilhas_mov_mediana, "-o", ms=2.5, color=estilo.SERIES[0], label="moving tracks")
        b.axhline(0, color=estilo.EIXO, lw=0.5)
        b.set_xlabel("Hours after predicted high water")
        if i == 0:
            b.set_ylabel("Median velocity (px s$^{-1}$)")
            b.legend(loc="center left")
            estilo.rotulo_painel(b, "b")
    fig.tight_layout()
    estilo.salvar(fig, SAIDAS / "figuras" / "figS_deriva_trilhas")


if __name__ == "__main__":
    main()
