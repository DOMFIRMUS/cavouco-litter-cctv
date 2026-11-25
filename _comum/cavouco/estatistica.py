"""Modelos e índices estatísticos do Artigo 2.

- ``ajustar_nb``: GLM binomial negativo (NB2) para contagens por janela, com
  offset log(esforço) e erros-padrão robustos agrupados por dia (a
  autocorrelação dentro do dia infla a significância se ignorada);
- ``eventos_chuva``: separa eventos de chuva numa série horária (intervalo seco
  mínimo, total mínimo);
- ``resposta_evento``: curva média do fluxo de itens em torno do início dos eventos;
- ``indice_histerese``: índice de Lloyd et al. (2016) entre ramo ascendente e
  descendente de uma variável de controle normalizada (que precisa subir e descer);
- ``curva_mv``: curva M(V) de primeira lavagem (itens acumulados x chuva acumulada no evento);
- ``correlacao_cruzada``: entre séries regulares com lacunas;
- ``total_bootstrap``: total diário/anual com bootstrap em blocos de dias e
  correção opcional pela precisão e revocação do contador.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def harmonicos(x, periodo, n=2, prefixo="h"):
    """sen/cos de 1..n harmônicos de um ciclo (horas do dia, fase da maré...)."""
    out = {}
    for k in range(1, n + 1):
        out[f"{prefixo}_s{k}"] = np.sin(2 * np.pi * k * np.asarray(x) / periodo)
        out[f"{prefixo}_c{k}"] = np.cos(2 * np.pi * k * np.asarray(x) / periodo)
    return pd.DataFrame(out)


def ajustar_nb(df: pd.DataFrame, formula: str, esforco: str = "esforco_min", grupo: str = "dia"):
    """Ajusta NB2 por máxima verossimilhança (statsmodels) com offset e cluster por ``grupo``.

    Sem sobredispersão (alpha -> 0, caso dos ~120 cruzamentos para montante) o NB2 degenera e o ajuste diverge;
    aí o modelo é Poisson, com os mesmos erros-padrão agrupados. O atributo ``familia`` diz qual foi usado."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    d = df[df[esforco] > 0].copy()
    d["_off"] = np.log(d[esforco])
    mod = smf.negativebinomial(formula, data=d, offset=d["_off"])
    kw = dict(disp=False, cov_type="cluster", cov_kwds={"groups": pd.factorize(d[grupo])[0]})
    res = mod.fit(method="bfgs", maxiter=2000, **kw)
    if not res.mle_retvals.get("converged", True) or not np.all(np.isfinite(res.bse)):
        # o BFGS às vezes para antes do ótimo (erros-padrão infinitos): Newton a partir de onde ele parou
        res = mod.fit(start_params=res.params, method="newton", maxiter=200, **kw)
    if np.all(np.isfinite(res.params)) and np.all(np.isfinite(res.bse)) and res.params.get("alpha", 1.0) > 1e-4:
        res.familia = "NB2"
        return res
    res = smf.glm(formula, data=d, offset=d["_off"], family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d[grupo])[0]})
    res.familia = "Poisson"
    return res


def razoes_taxa(res, alpha: float = 0.05) -> pd.DataFrame:
    """Razões de taxa (exp(β)) com IC robusto."""
    ci = res.conf_int(alpha)
    out = pd.DataFrame({"RR": np.exp(res.params), "ic_inf": np.exp(ci[0]), "ic_sup": np.exp(ci[1]),
                        "p": res.pvalues})
    return out.drop(index=[i for i in out.index if i == "alpha"], errors="ignore")


def eventos_chuva(chuva_h: pd.Series, limiar_mm_h: float = 0.2, seco_h: int = 6, total_min: float = 5.0) -> pd.DataFrame:
    """Eventos numa série horária regular (índice datetime). Devolve início, fim, total, pico, duração."""
    s = chuva_h.fillna(0.0)
    chove = s >= limiar_mm_h
    eventos, ini, ultimo = [], None, None
    for t, c in chove.items():
        if c:
            if ini is None:
                ini = t
            ultimo = t
        elif ini is not None and (t - ultimo) >= pd.Timedelta(hours=seco_h):
            eventos.append((ini, ultimo)); ini = None
    if ini is not None:
        eventos.append((ini, ultimo))
    linhas = []
    for a, b in eventos:
        seg = s[a:b]
        if seg.sum() >= total_min:
            linhas.append({"inicio": a, "fim": b + pd.Timedelta(hours=1), "total_mm": float(seg.sum()),
                           "pico_mm_h": float(seg.max()), "dur_h": float(len(seg)),
                           "t_pico": seg.idxmax()})
    return pd.DataFrame(linhas)


def resposta_evento(serie: pd.DataFrame, eventos: pd.DataFrame, col_n: str, col_esf: str = "esforco_min",
                    antes_h: int = 6, depois_h: int = 24, passo_min: int = 60) -> pd.DataFrame:
    """Taxa (itens/h) em janelas relativas ao início de cada evento, com esforço somado."""
    linhas = []
    for e in eventos.itertuples():
        a = e.inicio - pd.Timedelta(hours=antes_h); b = e.inicio + pd.Timedelta(hours=depois_h)
        seg = serie[(serie.index >= a) & (serie.index < b)]
        if not len(seg):
            continue
        rel = ((seg.index - e.inicio) / pd.Timedelta(minutes=passo_min)).astype(int)
        g = seg.groupby(rel).agg(n=(col_n, "sum"), esf=(col_esf, "sum"))
        g["evento"] = e.inicio
        linhas.append(g.reset_index(names="rel"))
    if not linhas:
        return pd.DataFrame()
    d = pd.concat(linhas)
    m = d.groupby("rel").agg(n=("n", "sum"), esf=("esf", "sum"), eventos=("evento", "nunique"))
    m["taxa_h"] = m.n / (m.esf / 60.0)
    return m


def indice_histerese(controle: np.ndarray, resposta: np.ndarray, n_pontos: int = 9) -> float:
    """Índice de histerese de Lloyd et al. (2016).

    Normaliza controle e resposta para [0, 1]; interpola a resposta nos ramos
    ascendente (até o pico do controle) e descendente nos mesmos níveis do
    controle e devolve a média de (asc − desc). Positivo = horário (resposta
    adiantada, típica de esgotamento de fonte).
    """
    c = np.asarray(controle, float); r = np.asarray(resposta, float)
    ok = np.isfinite(c) & np.isfinite(r)
    c, r = c[ok], r[ok]
    if len(c) < 5 or np.ptp(c) == 0 or np.ptp(r) == 0:
        return np.nan
    c = (c - c.min()) / np.ptp(c); r = (r - r.min()) / np.ptp(r)
    ip = int(np.argmax(c))
    if ip < 2 or ip > len(c) - 3:
        return np.nan
    niveis = np.linspace(0.1, 0.9, n_pontos)
    ca, ra = c[:ip + 1], r[:ip + 1]
    cd, rd = c[ip:][::-1], r[ip:][::-1]
    oa = np.argsort(ca); od = np.argsort(cd)
    asc = np.interp(niveis, ca[oa], ra[oa]); desc = np.interp(niveis, cd[od], rd[od])
    return float(np.mean(asc - desc))


def escoamento_reservatorio(chuva: np.ndarray, k_h: float = 1.0, dt_h: float = 1.0) -> np.ndarray:
    """Vazão relativa de um reservatório linear (constante k_h) alimentado pela chuva: um indicador do
    escoamento que, ao contrário da chuva, continua na recessão depois que ela para."""
    a = np.exp(-dt_h / k_h)
    q, out = 0.0, []
    for r in np.nan_to_num(np.asarray(chuva, float)):
        q = a * q + (1 - a) * max(r, 0.0)
        out.append(q)
    return np.array(out)


def curva_mv(chuva: np.ndarray, itens: np.ndarray, k_h: float = 1.0, dt_h: float = 1.0) -> dict:
    """Curva M(V) adimensional de primeira lavagem (Bertrand-Krajewski et al., 1998) e defasagem entre
    centroides, numa janela do evento em passos de dt_h.

    M = fração acumulada dos itens; V = fração acumulada do escoamento estimado da chuva por um
    reservatório linear (``escoamento_reservatorio``), para que os itens que chegam na recessão não
    fiquem todos em V = 1. Devolve b do ajuste M = V^b por mínimos quadrados (b < 1: itens adiantados
    em relação ao escoamento, primeira lavagem), ff30 (fração dos itens nos primeiros 30 % do
    escoamento) e a defasagem (h) entre o centroide dos itens e o da chuva.
    """
    from scipy.optimize import minimize_scalar
    r = np.clip(np.nan_to_num(np.asarray(chuva, float)), 0, None)
    n = np.clip(np.nan_to_num(np.asarray(itens, float)), 0, None)
    vazio = {"b": np.nan, "ff30": np.nan, "defasagem_centroide_h": np.nan}
    if r.sum() <= 0 or n.sum() <= 0 or len(r) < 3:
        return vazio
    q = escoamento_reservatorio(r, k_h, dt_h)
    v = np.concatenate([[0.0], np.cumsum(q) / q.sum()])
    m = np.concatenate([[0.0], np.cumsum(n) / n.sum()])
    ok = (v > 0) & (v < 1)
    sse = lambda lb: float(((m[ok] - v[ok] ** np.exp(lb)) ** 2).sum())  # noqa: E731
    b = float(np.exp(minimize_scalar(sse, bounds=(np.log(0.05), np.log(20.0)), method="bounded").x)) \
        if ok.sum() >= 2 else np.nan
    j = int(np.argmax(v >= 0.3))                      # primeiro passo que atinge 30 % do escoamento
    ff30 = float(m[j - 1] + (m[j] - m[j - 1]) * (0.3 - v[j - 1]) / (v[j] - v[j - 1]))
    t = (np.arange(len(r)) + 0.5) * dt_h
    return {"b": b, "ff30": ff30, "defasagem_centroide_h": float((t * n).sum() / n.sum() - (t * r).sum() / r.sum())}


def correlacao_cruzada(x: pd.Series, y: pd.Series, defasagens) -> pd.DataFrame:
    """corr(x_t, y_{t+k}) para k em ``defasagens`` (passos da série), com pares válidos."""
    out = []
    for k in defasagens:
        yk = y.shift(-k)
        m = x.notna() & yk.notna()
        out.append({"defasagem": k, "r": float(np.corrcoef(x[m], yk[m])[0, 1]) if m.sum() > 3 else np.nan,
                    "n": int(m.sum())})
    return pd.DataFrame(out)


def total_bootstrap(diario: pd.DataFrame, col_n: str, col_esf: str, horas_dia: float, n_boot: int = 2000,
                    precisao: float = 1.0, revocacao: float = 1.0, bloco: int = 7, semente: int = 0) -> dict:
    """Taxa média diária (itens/dia nas ``horas_dia`` observáveis) com IC por bootstrap em blocos.

    A correção pelo contador multiplica por precisão/revocação (cruzamentos
    falsos removidos, perdidos acrescentados).
    """
    d = diario[diario[col_esf] > 0].sort_index()
    h = horas_dia if np.isscalar(horas_dia) else pd.Series(horas_dia).reindex(d.index)   # escalar ou por dia
    taxa = d[col_n] / (d[col_esf] / 60.0) * h * precisao / revocacao
    v = taxa.to_numpy()
    rng = np.random.default_rng(semente)
    n = len(v)
    if n == 0:
        return {"media": np.nan, "ic_inf": np.nan, "ic_sup": np.nan, "n_dias": 0}
    nb = int(np.ceil(n / bloco))
    # circular: um bloco que passa do fim continua no começo, para que todo dia tenha a mesma chance de entrar
    # (sem isso os dias das pontas ficam sub-representados e o intervalo se desloca)
    vv = np.concatenate([v, v[:bloco - 1]])
    meds = []
    for _ in range(n_boot):
        ini = rng.integers(0, n, nb)
        amostra = np.concatenate([vv[i:i + bloco] for i in ini])[:n]
        meds.append(amostra.mean())
    return {"media": float(v.mean()), "ic_inf": float(np.percentile(meds, 2.5)),
            "ic_sup": float(np.percentile(meds, 97.5)), "n_dias": int(n)}
