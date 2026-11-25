"""Modelos de contagem do Artigo 2: GLM binomial negativo por sentido e classe.

Resposta: cruzamentos por janela de 10 min (jusante, montante; todas as classes e só plástico),
com offset log(minutos válidos de observação) e erros-padrão robustos agrupados por dia.

Hipóteses e termos:
- H1 (pulsos de chuva): log1p da chuva das 3 h anteriores e das 72 h anteriores (série horária do ECMWF IFS
  pelo Open-Meteo, que as colunas chamam de era5 — não é a reanálise ERA5, ver externos.era5_openmeteo; INMET
  em 2026 numa análise de sensibilidade) e período seco antecedente (acúmulo de fontes); a
  interação chuva de 3 h × período seco (o pulso cresce depois de estiagens longas?) vai num
  modelo à parte;
- H2 (maré): sen/cos da fase da M2 (0 = preamar) e a derivada da altura prevista (enchente
  represa o canal, vazante o esvazia); interação com o sentido avaliada pelos modelos separados;
- H3 (atividade humana): 2 harmônicos da hora do dia e indicador de fim de semana/feriado;
- H4 (sazonalidade): estação chuvosa (abr–ago), no modelo completo e num modelo sem os termos de chuva
  (efeito total da estação); sem termo de ano (ver TERMOS);
- testes conjuntos (Wald, covariância agrupada por dia) dos termos de maré e dos harmônicos da hora;
- incômodo (detectabilidade): brilho, fração saturada (reflexo especular) e vista.

Os cruzamentos para montante são poucos (~1 % do total, 02/11/2026): o modelo deles tem só os
termos de maré, chuva de 3 h, hora (1 harmônico) e vista, é Poisson quando não há sobredispersão
(``estatistica.ajustar_nb``), e o de plástico para montante não é ajustado. Um modelo de defasagens distribuídas (chuva em faixas de 0–1, 1–3, 3–6, 6–24 e
24–72 h antes da janela) dá o tempo de resposta dos cruzamentos para jusante à chuva.

Validação (19/11/2026, item A2-conf-07 da auditoria): para os três modelos principais e o de defasagens, o
modelo_resumo.json guarda também a dispersão de Pearson, a autocorrelação entre dias consecutivos dos resíduos de
Pearson somados por dia (``diagnostico``) e as razões de taxa e os testes conjuntos com erros-padrão agrupados por
semana ISO em vez de dia (``cluster_semana``; nos modelos de jusante, também a interação e a estação sem chuva dos
modelos à parte). São acréscimos: as demais saídas não mudam.

Saídas: saidas/tabelas/modelo_<resposta>.csv (razões de taxa), saidas/modelo_resumo.json,
saidas/tabelas/efeitos_<resposta>_<termo>.csv (previsões parciais para as figuras).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, estatistica as est, geometria, util  # noqa: E402

SAIDAS = config.ARTIGO2 / "saidas"
RESPOSTAS = {"jus_total": "n_total_jus", "mon_total": "n_total_mon", "jus_plastico": "n_plast_jus"}
TERMOS = [  # (termo da fórmula, coluna de que depende)
    ("np.log1p(era5_3h)", "era5_3h"), ("np.log1p(era5_72h)", "era5_72h"), ("np.log1p(era5_dias_secos)", "era5_dias_secos"),
    ("np.sin(fase_m2)", "fase_m2"), ("np.cos(fase_m2)", "fase_m2"), ("mare_dhdt_m_h", "mare_dhdt_m_h"),
    ("np.sin(2*np.pi*hora/24)", "hora"), ("np.cos(2*np.pi*hora/24)", "hora"),
    ("np.sin(4*np.pi*hora/24)", "hora"), ("np.cos(4*np.pi*hora/24)", "hora"),
    ("C(fim_semana_feriado)", "fim_semana_feriado"), ("C(chuvosa)", "chuvosa"), ("C(vista)", "vista"),
    ("z_brilho", "z_brilho"), ("z_saturada", "z_saturada"),
]
# Sem termo de ano: o ano e o enquadramento não se separam (2026 só nas vistas 4 e 5, e essas vistas só em 2026;
# a vista 2 só em 2024), e com os dois o modelo tinha termos sem estimativa (IC de 0 a infinito, 03/11/2026).
# As diferenças entre períodos ficam no termo da vista.
CHUVA = ("np.log1p(era5_3h)", "np.log1p(era5_72h)")
# conjuntos de termos que representam um só efeito: testados juntos (Wald, covariância agrupada por dia)
CONJUNTOS = {"mare": ["np.sin(fase_m2)", "np.cos(fase_m2)", "mare_dhdt_m_h"],
             "hora": ["np.sin(2*np.pi*hora/24)", "np.cos(2*np.pi*hora/24)", "np.sin(4*np.pi*hora/24)",
                      "np.cos(4*np.pi*hora/24)"]}
# montante (~1 % dos cruzamentos): só o que a H2 pede, para não ajustar ~20 parâmetros com ~100 eventos
TERMOS_MONTANTE = ["np.log1p(era5_3h)", "np.sin(fase_m2)", "np.cos(fase_m2)", "mare_dhdt_m_h",
                   "np.sin(2*np.pi*hora/24)", "np.cos(2*np.pi*hora/24)", "C(vista)"]
# H1 (o pulso cresce depois de estiagens longas?): interação num modelo à parte, com o log do período seco
# centrado, para que os efeitos principais da tabela continuem sendo os do modelo sem interação
INTERACAO = "np.log1p(era5_3h):l_secos_c"
DEFASAGENS = ["era5_0_1h", "era5_1_3h", "era5_3_6h", "era5_6_24h", "era5_24_72h"]


def formula(s: pd.DataFrame, y: str, chuva: list[str] | None = None) -> str:
    """Fórmula só com os termos cuja coluna varia nos dados (um termo constante torna a matriz singular).
    ``chuva``: troca os termos de chuva acumulada (3 e 72 h) por estas colunas, em log1p; lista vazia: sem chuva."""
    if y == "n_total_mon":
        return f"{y} ~ " + " + ".join(TERMOS_MONTANTE)
    termos = [t for t, c in TERMOS if s[c].nunique(dropna=True) > 1]
    if chuva is not None:
        termos = [f"np.log1p({c})" for c in chuva] + [t for t in termos if t not in CHUVA]
    return f"{y} ~ " + " + ".join(termos)


def testes_conjuntos(res) -> dict:
    """Wald conjunto (com a covariância agrupada do ajuste: por dia, ou por semana em ``cluster_semana``) de cada
    conjunto de termos presente no modelo."""
    nomes = [n.replace(" ", "") for n in res.params.index]      # o patsy põe espaços: np.sin(2 * np.pi * hora / 24)
    out = {}
    for k, termos in CONJUNTOS.items():
        t = [x for x in termos if x in nomes]
        if not t:
            continue
        R = np.zeros((len(t), len(nomes)))
        for i, x in enumerate(t):
            R[i, nomes.index(x)] = 1.0
        w = res.wald_test(R, scalar=True)
        out[k] = {"termos": t, "chi2": float(w.statistic), "gl": len(t), "p": float(w.pvalue)}
    return out


def diagnostico(res, s: pd.DataFrame) -> dict:
    """Validação do ajuste com os resíduos de Pearson (y − μ)/√Var(y), Var = μ + αμ² no NB2 e μ no Poisson:

    - dispersão de Pearson: soma dos quadrados dos resíduos / graus de liberdade residuais (``res.df_resid``; no NB2
      o statsmodels não desconta o α); perto de 1 quando a função de variância do modelo descreve a dos dados (os
      erros-padrão agrupados não dependem dela);
    - autocorrelação com defasagem de 1 dia dos resíduos somados por dia (correlação de Pearson entre a soma de um
      dia e a do dia seguinte), só nos pares de dias consecutivos com observação: o agrupamento por dia não cobre a
      correlação entre dias."""
    X = np.asarray(res.model.exog, float)
    mu = np.exp(X @ np.asarray(res.params, float)[:X.shape[1]] + np.asarray(res.model.offset, float))
    y = np.asarray(res.model.endog, float)
    alpha = float(res.params["alpha"]) if res.familia == "NB2" else 0.0
    rp = (y - mu) / np.sqrt(mu + alpha * mu ** 2)
    dias = pd.to_datetime(s.loc[res.model.data.row_labels, "dia"].to_numpy())
    por_dia = pd.Series(rp, index=dias).groupby(level=0).sum().sort_index()
    seg = np.diff(por_dia.index.to_numpy()) == np.timedelta64(1, "D")          # dia seguinte também observado
    x0, x1 = por_dia.to_numpy()[:-1][seg], por_dia.to_numpy()[1:][seg]
    return {"dispersao_pearson": float((rp ** 2).sum() / res.df_resid), "gl_resid": float(res.df_resid),
            "acf_resid_dia_lag1": float(np.corrcoef(x0, x1)[0, 1]) if seg.sum() >= 3 else float("nan"),
            "n_pares_dias_consecutivos": int(seg.sum()), "n_dias": int(len(por_dia))}


def semana_iso(s: pd.DataFrame) -> pd.Series:
    """Semana ISO de cada janela (ex.: 2024-W25), grupo dos erros-padrão de ``cluster_semana``."""
    iso = pd.to_datetime(s.dia).dt.isocalendar()
    return iso.year.astype(str) + "-W" + iso.week.astype(str).str.zfill(2)


def cluster_semana(sw: pd.DataFrame, form: str, res) -> dict:
    """O mesmo modelo com erros-padrão agrupados por semana ISO em vez de dia (sensibilidade à correlação entre dias
    próximos): razões de taxa, testes conjuntos e a maior diferença entre os coeficientes dos dois ajustes (esperada
    0, pois o agrupamento só muda a covariância)."""
    rw = est.ajustar_nb(sw, form, esforco="esforco_min", grupo="semana_iso")
    mesmo = rw.familia == res.familia and len(rw.params) == len(res.params)
    return {"grupo": "semana ISO", "n_semanas": int(sw.loc[rw.model.data.row_labels, "semana_iso"].nunique()),
            "familia": rw.familia,
            "dif_max_coef": float(np.max(np.abs(np.asarray(rw.params) - np.asarray(res.params)))) if mesmo else None,
            "rr": est.razoes_taxa(rw).reset_index(names="termo").to_dict(orient="records"),
            "testes": testes_conjuntos(rw)}


def imprimir_validacao(nome: str, dg: dict, cs: dict) -> None:
    print(nome, "validação:", {k: round(v, 3) if isinstance(v, float) else v for k, v in dg.items()},
          f"| semana ISO: {cs['n_semanas']} grupos, {cs['familia']}, dif. máx. dos coeficientes {cs['dif_max_coef']}",
          flush=True)


def preparar() -> pd.DataFrame:
    s = pd.read_parquet(config.DADOS / "series" / "serie_10min_analise.parquet")
    geo = geometria.carregar()
    validas = [v for v, g in geo.items() if g.get("valida")]
    s = s[s.vista.isin(validas) & (s.esforco_min >= 2)].copy()
    s = s.dropna(subset=["era5_1h", "era5_3h", "era5_6h", "era5_24h", "era5_72h", "fase_m2", "mare_dhdt_m_h", "brilho"])
    s["era5_dias_secos"] = s.era5_dias_secos.fillna(0)          # sem teto: o log1p já comprime as estiagens longas
    s["l_secos_c"] = np.log1p(s.era5_dias_secos) - np.log1p(s.era5_dias_secos).mean()
    # chuva por faixa de horas antes do fim da janela (modelo de defasagens distribuídas)
    s["era5_0_1h"] = s.era5_1h
    for (a, b) in ((1, 3), (3, 6), (6, 24), (24, 72)):
        s[f"era5_{a}_{b}h"] = (s[f"era5_{b}h"] - s[f"era5_{a}h"]).clip(lower=0)
    for c, z in (("brilho", "z_brilho"), ("frac_saturada", "z_saturada")):
        s[z] = (s[c] - s[c].mean()) / s[c].std()
    s["vista"] = s.vista.astype(int)
    return s


def main():
    util.baixar_prioridade()
    s = preparar()
    (SAIDAS / "tabelas").mkdir(parents=True, exist_ok=True)
    resumo = {"n_janelas": int(len(s)), "horas_esforco": float(s.esforco_min.sum() / 60), "n_dias": int(s.dia.nunique()),
              "modelos": {}}
    sw = s.assign(semana_iso=semana_iso(s))      # cópia com a semana ISO: s e as saídas que dependem dele não mudam
    for nome, y in RESPOSTAS.items():
        if y not in s or s[y].sum() < 20:
            continue
        res = est.ajustar_nb(s, formula(s, y), esforco="esforco_min", grupo="dia")
        # validação (A2-conf-07): gravada no fim do resumo do modelo, depois das chaves que já existiam
        validacao = {"diagnostico": diagnostico(res, s), "cluster_semana": cluster_semana(sw, formula(s, y), res)}
        rr = est.razoes_taxa(res)
        rr.to_csv(SAIDAS / "tabelas" / f"modelo_{nome}.csv")
        resumo["modelos"][nome] = {"n_eventos": int(s[y].sum()), "familia": res.familia, "aic": float(res.aic),
                                   "alpha": float(res.params.get("alpha", np.nan)), "llf": float(res.llf),
                                   "rr": rr.reset_index(names="termo").to_dict(orient="records"),
                                   "testes": testes_conjuntos(res)}
        # efeitos parciais: previsão em grade de cada termo contínuo, demais termos na referência
        ref = s.median(numeric_only=True)
        base = pd.DataFrame([ref] * 200)
        for col in ("vista", "ano"):
            base[col] = s[col].mode().iat[0]
        base["fim_semana_feriado"] = False; base["chuvosa"] = True; base["esforco_min"] = 60.0
        grades = {"era5_3h": np.linspace(0, s.era5_3h.quantile(0.995), 200),
                  "fase_m2": np.linspace(0, 2 * np.pi, 200), "hora": np.linspace(s.hora.min(), s.hora.max(), 200)}
        # na grade da fase da M2, a derivada da maré acompanha a fase (média de dh/dt das janelas em cada hora do
        # ciclo): as duas andam juntas (r = −0,95) e mantê-la na mediana dava uma curva que o modelo não descreve
        fb = np.floor(s.fase_m2 / (2 * np.pi) * 24).clip(0, 23)
        dh = s.groupby(fb).mare_dhdt_m_h.mean().reindex(range(24)).interpolate(limit_direction="both")
        centros = (np.arange(24) + 0.5) / 24 * 2 * np.pi
        for termo, g in grades.items():
            b = base.copy(); b[termo] = g
            if termo == "fase_m2":
                b["mare_dhdt_m_h"] = np.interp(g, centros, dh.to_numpy(), period=2 * np.pi)
            p = res.get_prediction(b, offset=np.log(b.esforco_min)).summary_frame()
            p = p.rename(columns={"mean": "predicted", "mean_ci_lower": "ci_lower", "mean_ci_upper": "ci_upper"})  # GLM
            pd.DataFrame({termo: g, "taxa_h": p["predicted"], "ic_inf": p.get("ci_lower", np.nan),
                          "ic_sup": p.get("ci_upper", np.nan)}).to_csv(SAIDAS / "tabelas" / f"efeitos_{nome}_{termo}.csv", index=False)
        print(nome, rr.round(3).to_string(), flush=True)
        if y != "n_total_mon":
            ri = est.razoes_taxa(est.ajustar_nb(s, formula(s, y) + " + " + INTERACAO, esforco="esforco_min", grupo="dia"))
            resumo["modelos"][nome]["interacao"] = ri.loc[INTERACAO].to_dict()
            print(nome, "interação", ri.loc[INTERACAO].round(3).to_dict(), flush=True)
            # H4: o mesmo modelo sem os termos de chuva dá o efeito total da estação chuvosa (ajustado pela vista);
            # comparado com o do modelo completo, diz quanto da sazonalidade passa pela chuva
            rs = est.razoes_taxa(est.ajustar_nb(s, formula(s, y, chuva=[]), esforco="esforco_min", grupo="dia"))
            resumo["modelos"][nome]["estacao_sem_chuva"] = rs.loc["C(chuvosa)[T.True]"].to_dict()
            print(nome, "estação sem chuva", rs.loc["C(chuvosa)[T.True]"].round(3).to_dict(), flush=True)
            # os dois testes de hipótese dos modelos à parte também com erros-padrão agrupados por semana ISO
            validacao["cluster_semana"]["interacao"] = est.razoes_taxa(est.ajustar_nb(
                sw, formula(s, y) + " + " + INTERACAO, esforco="esforco_min", grupo="semana_iso")).loc[INTERACAO].to_dict()
            validacao["cluster_semana"]["estacao_sem_chuva"] = est.razoes_taxa(est.ajustar_nb(
                sw, formula(s, y, chuva=[]), esforco="esforco_min", grupo="semana_iso")).loc["C(chuvosa)[T.True]"].to_dict()
        resumo["modelos"][nome].update(validacao)
        imprimir_validacao(nome, validacao["diagnostico"], validacao["cluster_semana"])
    # tempo de resposta à chuva: defasagens distribuídas, cruzamentos para jusante
    f_dl = formula(s, "n_total_jus", chuva=DEFASAGENS)
    res = est.ajustar_nb(s, f_dl, esforco="esforco_min", grupo="dia")
    rr = est.razoes_taxa(res)
    rr.to_csv(SAIDAS / "tabelas" / "modelo_jus_total_defasagens.csv")
    resumo["defasagens_jus_total"] = {"familia": res.familia, "alpha": float(res.params.get("alpha", np.nan)),
                                      "aic": float(res.aic), "rr": rr.reset_index(names="termo").to_dict(orient="records")}
    print("defasagens", rr.round(3).to_string(), flush=True)
    resumo["defasagens_jus_total"].update(diagnostico=diagnostico(res, s), cluster_semana=cluster_semana(sw, f_dl, res))
    imprimir_validacao("defasagens", resumo["defasagens_jus_total"]["diagnostico"],
                       resumo["defasagens_jus_total"]["cluster_semana"])
    util.salvar_json(resumo, SAIDAS / "modelo_resumo.json")


if __name__ == "__main__":
    main()
