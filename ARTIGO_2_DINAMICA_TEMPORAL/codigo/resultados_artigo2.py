"""Coletor do Artigo 2: lê as saídas das análises e grava os números do manuscrito.

saidas/resultados_artigo2.json        valores brutos
saidas/resultados_artigo2_texto.json  {chave: texto formatado} para os {{marcadores}} do manuscrito
                                      (inclui TABLE_MODELO, TABLE_FLUXOS e as tabelas TABELA_S_* do material
                                      suplementar em Markdown)
Chaves ausentes ficam fora do JSON; o construtor do manuscrito as acusa como [[chave]].
Os valores de p vêm com o sinal ("= 0.034", "< 0.001"): no texto, *p* {{chave}}.

A chuva (colunas e chaves era5_*) é a série horária do ECMWF IFS pelo Open-Meteo, não a reanálise ERA5
(externos.era5_openmeteo): os nomes internos ficaram, mas nenhum texto gerado aqui diz ERA5 (19/11/2026).
Rodar com o Python do venv cavouco: as chaves versao_* vêm do ambiente que roda o coletor.
"""
from __future__ import annotations

import platform
import sys
from decimal import ROUND_HALF_UP, Decimal
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, util  # noqa: E402

SAI = config.ARTIGO2 / "saidas"
M2_H = 12.4206012
MESES_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
            "November", "December"]
TERMOS = {  # termo do modelo -> (chave, rótulo na tabela)
    "np.log1p(era5_3h)": ("chuva3h", "Rainfall in the previous 3 h, log(1 + mm)"),
    "np.log1p(era5_72h)": ("chuva72h", "Rainfall in the previous 72 h, log(1 + mm)"),
    "np.log1p(era5_dias_secos)": ("secos", "Antecedent dry period, log(1 + d)"),
    "mare_dhdt_m_h": ("dhdt", "Rate of change of the tide (per 0.1 m h⁻¹)"),
    "C(fim_semana_feriado)[T.True]": ("fds", "Weekend or holiday"),
    "C(chuvosa)[T.True]": ("chuvosa", "Rainy season (April–August)"),
    "z_brilho": ("brilho", "Image brightness (z)"),
    "z_saturada": ("saturada", "Specular glare (z)"),
}
MODELOS = {"jus_total": "Downstream, all classes", "mon_total": "Upstream, all classes",
           "jus_plastico": "Downstream, plastic"}
# rótulos de todos os termos (tabelas do material suplementar); o patsy escreve np.sin(2 * np.pi * hora / 24)
ROTULOS = {
    "np.log1p(era5_3h)": "Rainfall, previous 3 h (log(1 + mm))",
    "np.log1p(era5_72h)": "Rainfall, previous 72 h (log(1 + mm))",
    "np.log1p(era5_dias_secos)": "Antecedent dry period (log(1 + d))",
    "np.log1p(era5_0_1h)": "Rainfall 0–1 h before (log(1 + mm))",
    "np.log1p(era5_1_3h)": "Rainfall 1–3 h before (log(1 + mm))",
    "np.log1p(era5_3_6h)": "Rainfall 3–6 h before (log(1 + mm))",
    "np.log1p(era5_6_24h)": "Rainfall 6–24 h before (log(1 + mm))",
    "np.log1p(era5_24_72h)": "Rainfall 24–72 h before (log(1 + mm))",
    "np.sin(fase_m2)": "M2 phase, sine", "np.cos(fase_m2)": "M2 phase, cosine",
    "mare_dhdt_m_h": "Rate of change of the tide (per 0.1 m h⁻¹)",
    "np.sin(2*np.pi*hora/24)": "Hour of day, 24-h sine", "np.cos(2*np.pi*hora/24)": "Hour of day, 24-h cosine",
    "np.sin(4*np.pi*hora/24)": "Hour of day, 12-h sine", "np.cos(4*np.pi*hora/24)": "Hour of day, 12-h cosine",
    "C(fim_semana_feriado)[T.True]": "Weekend or holiday", "C(chuvosa)[T.True]": "Rainy season (April–August)",
    "C(vista)[T.3]": "Framing 3 (vs framing 2)", "C(vista)[T.4]": "Framing 4 (vs framing 2)",
    "C(vista)[T.5]": "Framing 5 (vs framing 2)",
    "z_brilho": "Image brightness (z)", "z_saturada": "Specular glare (z)",
}
# testes de hipótese de cada modelo, na ordem da tabela (A2-multi-06): (nome, termo do modelo principal); None =
# teste à parte (interação e estação sem chuva: modelos à parte; maré e hora: Wald conjunto). O de montante só tem
# chuva3h, mare_conj e hora_conj, e a família de Holm de cada modelo é a dos testes que ele tem.
HIPOTESES = [("chuva3h", "np.log1p(era5_3h)"), ("chuva72h", "np.log1p(era5_72h)"),
             ("secos", "np.log1p(era5_dias_secos)"), ("interacao", None), ("mare_conj", None),
             ("fds", "C(fim_semana_feriado)[T.True]"), ("hora_conj", None), ("chuvosa", "C(chuvosa)[T.True]"),
             ("estacao_total", None)]
# linhas da tabela das razões de taxa (TABLE_MODELO, material suplementar): (tipo, teste de hipótese da coluna de
# Holm ou None, termo ou chave do resumo, rótulo). tipo "rr": termo do modelo principal; "sep": efeito de um modelo
# à parte; "conj": Wald conjunto
LINHAS_MODELO = [
    ("rr", "chuva3h", "np.log1p(era5_3h)", TERMOS["np.log1p(era5_3h)"][1]),
    ("rr", "chuva72h", "np.log1p(era5_72h)", TERMOS["np.log1p(era5_72h)"][1]),
    ("rr", "secos", "np.log1p(era5_dias_secos)", TERMOS["np.log1p(era5_dias_secos)"][1]),
    ("sep", "interacao", "interacao", "3-h rainfall × antecedent dry period (separate model)"),
    ("conj", "mare_conj", "mare", "Tidal terms, joint Wald test"),
    ("rr", None, "mare_dhdt_m_h", TERMOS["mare_dhdt_m_h"][1]),
    ("rr", "fds", "C(fim_semana_feriado)[T.True]", TERMOS["C(fim_semana_feriado)[T.True]"][1]),
    ("conj", "hora_conj", "hora", "Diel harmonics, joint Wald test"),
    ("rr", "chuvosa", "C(chuvosa)[T.True]", TERMOS["C(chuvosa)[T.True]"][1]),
    ("sep", "estacao_total", "estacao_sem_chuva", "Rainy season, without the rainfall terms (separate model)"),
    ("rr", None, "z_brilho", TERMOS["z_brilho"][1]),
    ("rr", None, "z_saturada", TERMOS["z_saturada"][1]),
]
# como cada modelo entra nas frases geradas sobre o agrupamento por semana (A2-conf-07)
FRASE_MODELO = {"jus_total": "for downstream crossings of all classes", "jus_plastico": "for plastic",
                "mon_total": "for upstream crossings", "dl": "in the distributed-lag model"}
# nome de cada teste de hipótese (HIPOTESES) na frase gerada sobre o Holm com erros-padrão por semana (A2-conf-07)
NOME_TESTE = {"chuva3h": "3-h rainfall", "chuva72h": "72-h rainfall", "secos": "the antecedent dry period",
              "interacao": "the interaction of 3-h rainfall and the antecedent dry period",
              "mare_conj": "the joint tidal test", "fds": "the weekend", "hora_conj": "the joint diel test",
              "chuvosa": "the rainy season", "estacao_total": "the rainy season without the rainfall terms"}
# versões citadas nos Métodos (A2-conf-03): chave -> pacote pip; versao_ultralytics fica disponível, sem uso nas
# partes em 19/11/2026
PACOTES = {"versao_statsmodels": "statsmodels", "versao_scipy": "scipy", "versao_utide": "utide",
           "versao_opencv": "opencv-python", "versao_ultralytics": "ultralytics"}


def f2(x, d=2):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def pct(x, d=0):
    return f"{100 * x:.{d}f} %"


def pfmt(p) -> str:
    """p com o sinal, para *p* {{chave}} no texto; 3 casas abaixo de 0,1 (0.049 não vira 0.05)."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "—"
    return "< 0.001" if p < 0.001 else (f"= {p:.3f}" if p < 0.1 else f"= {p:.2f}")


# a derivada da maré vai de −0,65 a 0,67 m/h (DP 0,29): a razão de taxa sai por 0,1 m/h, não por 1 m/h
POR_DHDT = 0.1


def reescalar_dhdt(rrs: list[dict]) -> list[dict]:
    """Razões de taxa com a de mare_dhdt_m_h expressa por POR_DHDT m/h (RR^0,1, e o mesmo nos limites do IC)."""
    return [{**r, "RR": r["RR"] ** POR_DHDT, "ic_inf": r["ic_inf"] ** POR_DHDT, "ic_sup": r["ic_sup"] ** POR_DHDT}
            if r["termo"].replace(" ", "") == "mare_dhdt_m_h" else r for r in rrs]


def ic(r, d=2) -> str:
    return f"{f2(r['ic_inf'], d)}–{f2(r['ic_sup'], d)}"


def pnum(p) -> str:
    """p sem o sinal, para as células das tabelas (< 0.001, 0.034, 0.26)."""
    s = pfmt(p)
    return s[2:] if s.startswith("= ") else s


def menos(txt: str) -> str:
    """Sinal de menos tipográfico (U+2212) nos números negativos."""
    return txt.replace("-", "−")


def meio_acima(x, d=1) -> str:
    """Arredondamento escolar (meio para cima) do número decimal escrito: 10.35 -> 10.4. O f"{x:.1f}" do f2 age
    sobre o float binário (10.3499...) e dá 10.3."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def hhmm(h: float) -> str:
    """Hora local decimal -> hh:mm, arredondada a 10 min (11.525 -> 11:30; 5.167 -> 05:10)."""
    m10 = int(np.floor(h * 6 + 0.5)) * 10 % 1440
    return f"{m10 // 60:02d}:{m10 % 60:02d}"


def holm(ps: list[float]) -> list[float]:
    """p ajustados pelo método de Holm (1979), na ordem dada: o k-ésimo menor vira max_{j<=k} min(1, (m − j + 1) p_(j))."""
    m = len(ps)
    adj, acc = [0.0] * m, 0.0
    for i, j in enumerate(sorted(range(m), key=lambda j: ps[j])):
        acc = max(acc, min(1.0, (m - i) * ps[j]))
        adj[j] = acc
    return adj


def testes_hipotese(v: dict, rr_k: dict) -> dict:
    """p sem ajuste dos testes de hipótese (HIPOTESES) que o modelo tem, na ordem da tabela."""
    out = {}
    for nome, termo in HIPOTESES:
        if termo is not None:
            r = rr_k.get(termo)
        elif nome == "interacao":
            r = v.get("interacao")
        elif nome == "estacao_total":
            r = v.get("estacao_sem_chuva")
        else:                                                    # mare_conj, hora_conj
            r = (v.get("testes") or {}).get(nome[:-len("_conj")])
        if r is not None and np.isfinite(r["p"]):
            out[nome] = float(r["p"])
    return out


def lado_de_1(r) -> int:
    """+1 se o IC fica todo acima de 1, −1 se todo abaixo, 0 se contém 1."""
    return 1 if r["ic_inf"] > 1 else (-1 if r["ic_sup"] < 1 else 0)


def rotulo_frase(termo: str) -> str:
    """Rótulo do termo para o meio de uma frase: inicial minúscula, menos em siglas (M2)."""
    t = ROTULOS.get(termo.replace(" ", ""), termo)
    return t[0].lower() + t[1:] if len(t) > 1 and t[1].islower() else t


def juntar(itens: list[str]) -> str:
    return "; ".join(itens) if itens else "none"


def versoes(T: dict, R: dict) -> None:
    """versao_* do Python e dos pacotes, do ambiente que roda o coletor (o venv cavouco, em que as análises rodaram),
    conferidas com os pinos do requirements.txt do depósito; uma diferença só gera aviso."""
    req = config.PROJETO / "requirements.txt"                     # na cópia pública, a raiz do repositório
    if not req.exists():
        req = config.PROJETO / "DEPOSITO_GITHUB_ZENODO" / "cavouco-litter-cctv" / "requirements.txt"
    pinos = {}
    if req.exists():
        for ln in req.read_text(encoding="utf-8").splitlines():
            if "==" in ln:
                nome, _, v = ln.partition("==")
                pinos[nome.strip().lower()] = v.strip()
    R["versoes"] = {"python": platform.python_version()}       # sem o caminho do executável (as saídas vão ao depósito)
    T["versao_python"] = platform.python_version()
    for chave, pacote in PACOTES.items():
        try:
            v = metadata.version(pacote)
        except metadata.PackageNotFoundError:
            print(f"AVISO: {pacote} não está instalado neste Python ({sys.executable}); {chave} fica sem valor")
            continue
        R["versoes"][pacote] = v
        if pinos and pinos.get(pacote) != v:
            print(f"AVISO: {pacote} {v} difere do requirements.txt do depósito ({pinos.get(pacote)})")
        # OpenCV: a versão da biblioteca (cv2.__version__ = 5.0.0), sem o número de build do pacote pip (5.0.0.93)
        T[chave] = ".".join(v.split(".")[:3]) if pacote == "opencv-python" else v


def efeito_ciclico(arq: Path, col: str, periodo: float):
    """Razão entre o máximo e o mínimo da taxa prevista ao longo de um ciclo e a posição do máximo."""
    if not arq.exists():
        return None
    d = pd.read_csv(arq)
    if d.taxa_h.notna().sum() < 2:                   # modelo que não convergiu: sem previsão
        return None
    i, j = d.taxa_h.idxmax(), d.taxa_h.idxmin()
    return {"razao": float(d.taxa_h[i] / d.taxa_h[j]) if d.taxa_h[j] > 0 else np.nan,
            "pico": float(d[col][i] / (2 * np.pi) * periodo) if col == "fase_m2" else float(d[col][i]),
            "vale": float(d[col][j] / (2 * np.pi) * periodo) if col == "fase_m2" else float(d[col][j])}


def validacao_modelos(m: dict, T: dict, R: dict) -> None:
    """Chaves da validação dos modelos (A2-conf-07; 04_modelo_contagens.py, ``diagnostico`` e ``cluster_semana``):
    dispersão de Pearson, autocorrelação dos resíduos de Pearson somados por dia entre dias consecutivos e o que muda
    com os erros-padrão agrupados por semana ISO em vez de dia: intervalos de 95 % que passam a conter 1 ou deixam de
    conter, testes conjuntos que cruzam p = 0,05, a razão entre as larguras (log) dos intervalos e o Holm refeito com
    os p por semana (mesma família de cada modelo; holm_p_*_semana e os testes cujo p ajustado cruza 0,05)."""
    mods = dict(m["modelos"])
    if m.get("defasagens_jus_total"):
        mods["dl"] = m["defasagens_jus_total"]
    n_pares = None
    for k, v in mods.items():
        dg = v.get("diagnostico")
        if dg:
            T[f"mod_{k}_disp_pearson"] = f2(dg["dispersao_pearson"])
            T[f"mod_{k}_acf_dia_lag1"] = menos(f2(dg["acf_resid_dia_lag1"]))
            n_pares = n_pares or dg["n_pares_dias_consecutivos"]
    if n_pares:
        T["mod_n_pares_dias"] = f"{n_pares:,}"
        T["mod_acf_dia_lim95"] = f2(1.96 / np.sqrt(n_pares))      # ± limite de 95 % de uma autocorrelação nula
    chaves = {t: c for t, (c, _) in TERMOS.items()}
    hipoteses = dict(HIPOTESES)
    inc, exc, conj, hip, razoes, n_sem = [], [], [], [], [], set()
    holm_sem, holm_muda = {}, []

    def comparar(k, t, rd, rw, rotulo, chave):
        razoes.append(np.log(rw["ic_sup"] / rw["ic_inf"]) / np.log(rd["ic_sup"] / rd["ic_inf"]))
        if lado_de_1(rd) != lado_de_1(rw):
            item = f"{rotulo} {FRASE_MODELO[k]} ({ic(rd)} by day, {ic(rw)} by week)"
            (inc if lado_de_1(rw) == 0 else exc).append(item)
            if k != "dl" and chave in hipoteses:
                hip.append(item)

    for k, v in mods.items():
        cs = v.get("cluster_semana")
        if not cs:
            continue
        n_sem.add(cs["n_semanas"])
        cs["rr"] = reescalar_dhdt(cs["rr"])                        # dh/dt por 0,1 m/h, como nas tabelas
        sem = {r["termo"]: r for r in cs["rr"]}
        for r in v["rr"]:
            t, rw = r["termo"], sem.get(r["termo"])
            if t == "Intercept" or rw is None:
                continue
            comparar(k, t, r, rw, rotulo_frase(t), chaves.get(t))
            if k != "dl" and t in chaves:
                T[f"rr_{k}_{chaves[t]}_ic_semana"] = ic(rw)
            elif k == "dl" and t.startswith("np.log1p(era5_") and t.endswith("h)") and "dias" not in t:
                T[f"dl_rr_{t[len('np.log1p(era5_'):-1]}_ic_semana"] = ic(rw)
        for chave, rotulo in (("interacao", "the interaction of 3-h rainfall and the antecedent dry period"),
                              ("estacao_sem_chuva", "the rainy season in the model without the rainfall terms")):
            if v.get(chave) and cs.get(chave):
                nome = "estacao_total" if chave == "estacao_sem_chuva" else chave
                comparar(k, chave, v[chave], cs[chave], rotulo, nome)
                T[f"rr_{k}_{nome}_ic_semana"] = ic(cs[chave])
        for c, tw in (cs.get("testes") or {}).items():
            td = (v.get("testes") or {}).get(c)
            if td is None:                                          # o de defasagens não tem testes por dia
                continue
            T[f"p_{k}_{c}_conj_semana"] = pfmt(tw["p"])
            if (td["p"] < 0.05) != (tw["p"] < 0.05):
                item = (f"the joint {'tidal' if c == 'mare' else 'diel'} test {FRASE_MODELO[k]} "
                        f"(*p* {pfmt(td['p'])} by day, *p* {pfmt(tw['p'])} by week)")
                conj.append(item); hip.append(item)
        # Holm com os p por semana (A2-conf-07): a mesma família de testes do modelo (testes_hipotese, como no Holm
        # por dia de main), para o material suplementar dizer se algum p ajustado cruza 0,05 com o agrupamento por semana
        dia = (R.get("holm") or {}).get(k)
        if dia:
            f_sem = testes_hipotese(cs, sem)
            if list(f_sem) != list(dia):
                print(f"AVISO: {k}: testes por semana {list(f_sem)} != por dia {list(dia)}; Holm por semana omitido")
            else:
                adj = dict(zip(f_sem, holm(list(f_sem.values()))))
                holm_sem[k] = {t: {"p": f_sem[t], "p_holm": adj[t]} for t in f_sem}
                for t, p in adj.items():
                    T[f"holm_p_{k}_{t}_semana"] = pfmt(p)
                    if (dia[t]["p_holm"] < 0.05) != (p < 0.05):
                        holm_muda.append(f"{NOME_TESTE[t]} {FRASE_MODELO[k]} (Holm-adjusted *p* "
                                         f"{pfmt(dia[t]['p_holm'])} by day, *p* {pfmt(p)} by week)")
    if not n_sem:
        return
    T["mod_n_semanas"] = " and ".join(str(n) for n in sorted(n_sem))
    T["semana_ic_incluem_1"] = juntar(inc); T["semana_n_ic_incluem_1"] = str(len(inc))
    T["semana_ic_excluem_1"] = juntar(exc); T["semana_n_ic_excluem_1"] = str(len(exc))
    T["semana_conj_mudam"] = juntar(conj)
    T["semana_hipoteses_mudam"] = juntar(hip)
    T["semana_razao_ep_min"] = f2(min(razoes)); T["semana_razao_ep_max"] = f2(max(razoes))
    T["semana_holm_mudam"] = juntar(holm_muda); T["semana_n_holm_mudam"] = str(len(holm_muda))
    R["cluster_semana"] = {"ic_incluem_1": inc, "ic_excluem_1": exc, "conj_mudam": conj, "hipoteses_mudam": hip,
                           "holm_mudam": holm_muda,
                           "razao_largura_ic_min": float(min(razoes)), "razao_largura_ic_max": float(max(razoes))}
    R["holm_semana"] = holm_sem


def tabela_termos(modelos: dict, legenda: str, rotulo: str) -> str:
    """Tabela Markdown com todas as razões de taxa (IC 95 %) de um ou mais modelos {título da coluna: lista rr}."""
    termos = []
    for rrs in modelos.values():
        for r in rrs:
            t = r["termo"].replace(" ", "")
            if t != "Intercept" and t not in termos:
                termos.append(t)
    linhas = ["| Term | " + " | ".join(modelos) + " |", "|---|" + "---|" * len(modelos)]
    por = {k: {r["termo"].replace(" ", ""): r for r in v} for k, v in modelos.items()}
    for t in termos:
        cel = []
        for k in modelos:
            r = por[k].get(t)
            cel.append("—" if r is None else f"{f2(r['RR'])} ({ic(r)})")
        linhas.append(f"| {ROTULOS.get(t, t)} | " + " | ".join(cel) + " |")
    return f"Table: {legenda} {{#{rotulo}}}\n\n" + "\n".join(linhas)


def main():
    R, T = {}, {}
    # --- cobertura da série ---
    s = pd.read_parquet(config.DADOS / "series" / "serie_10min_analise.parquet")
    s = s[s.esforco_min > 0]
    t0, t1 = pd.to_datetime(s.bin).min(), pd.to_datetime(s.bin).max()
    R["cobertura"] = {"horas": float(s.esforco_min.sum() / 60), "dias": int(pd.to_datetime(s.bin).dt.normalize().nunique()),
                      "janelas": int(len(s)), "inicio": str(t0), "fim": str(t1),
                      "cruz_jus": int(s.n_total_jus.sum()), "cruz_mon": int(s.n_total_mon.sum())}
    T["n_horas_analise"] = f"{R['cobertura']['horas']:,.0f}"
    T["n_dias_analise"] = f"{R['cobertura']['dias']:,}"
    T["periodo_analise"] = f"{MESES_EN[t0.month - 1]} {t0.year} to {MESES_EN[t1.month - 1]} {t1.year}"
    T["n_cruz_jus"] = f"{R['cobertura']['cruz_jus']:,}"; T["n_cruz_mon"] = f"{R['cobertura']['cruz_mon']:,}"
    tot = R["cobertura"]["cruz_jus"] + R["cobertura"]["cruz_mon"]
    T["frac_mon"] = pct(R["cobertura"]["cruz_mon"] / tot, 1) if tot else "—"
    # esforço por vista e estação (as vistas 2 e 5 só na estação chuvosa)
    h = s.assign(h=s.esforco_min / 60).pivot_table(index="vista", columns="chuvosa", values="h", aggfunc="sum")
    for v in h.index:
        for est_, nome in ((True, "chuvosa"), (False, "seca")):
            T[f"esforco_v{int(v)}_{nome}"] = f"{float(np.nan_to_num(h.loc[v].get(est_, 0))):,.0f}"
    # dias com >= 1 mm na série do IFS (por que a contagem de dias secos não serve e o período seco vem dos eventos)
    era = pd.read_csv(config.DADOS / "externos" / "era5_openmeteo_horario.csv", parse_dates=["inicio_hora"])
    dia = era.set_index("inicio_hora").chuva_era5_mm.resample("D").sum()
    dia = dia[(dia.index >= t0.normalize()) & (dia.index <= t1.normalize())]
    T["era5_frac_dias_1mm"] = pct((dia >= 1).mean())
    # estação chuvosa (abr–ago): os meses cuja chuva média na série do IFS, nos meses completos do registro, passa da média
    # mensal; dá a mesma definição usada nos modelos
    mes = era.set_index("inicio_hora").chuva_era5_mm.resample("MS").sum()
    mes = mes[(mes.index >= pd.Timestamp("2024-03-01")) & (mes.index < pd.Timestamp("2026-07-01"))]
    clim = mes.groupby(mes.index.month).mean()
    acima = [m for m in clim.index if clim[m] > clim.mean()]
    T["era5_media_mensal_mm"] = f"{clim.mean():.0f}"
    T["era5_meses_chuvosos"] = (f"{MESES_EN[acima[0] - 1]} to {MESES_EN[acima[-1] - 1]}"
                                if acima == list(range(acima[0], acima[-1] + 1)) else ", ".join(MESES_EN[m - 1] for m in acima))
    info = config.DADOS / "series" / "serie_10min_info.json"
    if info.exists() and util.ler_json(info).get("amostra_de_teste"):
        T["AVISO_AMOSTRA"] = "[ATENÇÃO: série de teste (amostra), não a série completa do acervo]"
    # --- maré ---
    mc = pd.read_csv(config.DADOS / "externos" / "mare_constantes_recife_uhslc712.csv").set_index("componente")
    T["m2_amp"] = f"{mc.loc['M2', 'amplitude_m']:.2f}"; T["m2_amp_dp"] = f"{mc.loc['M2', 'dp_amplitude_m']:.3f}"
    T["m2_fase_dp"] = f"{mc.loc['M2', 'dp_fase_graus']:.1f}"; T["s2_amp"] = f"{mc.loc['S2', 'amplitude_m']:.2f}"
    T["mare_n_anos"] = str(int(mc.loc["M2", "n_anos"]))
    a = mc.amplitude_m
    T["mare_fator_forma"] = f2((a["K1"] + a["O1"]) / (a["M2"] + a["S2"]))
    linhas = ["| Constituent | Amplitude (m) | SD of amplitude (m) | Phase (°) | SD of phase (°) |", "|---|---|---|---|---|"]
    for comp, r in mc.sort_values("amplitude_m", ascending=False).iterrows():
        linhas.append(f"| {comp} | {r.amplitude_m:.3f} | {r.dp_amplitude_m:.3f} | {r.fase_graus:.1f} | {r.dp_fase_graus:.1f} |")
    T["TABELA_S_MARE"] = ("Table: Harmonic constants fitted with UTide to the hourly sea level of the Recife gauge (UHSLC "
                          "station 712, 1955–1968): amplitude and Greenwich phase lag from the full record, and standard "
                          "deviations of the year-by-year fits. {#tab:s_mare}\n\n" + "\n".join(linhas))
    # --- contador (validação do Artigo 1) e eventos/fluxos ---
    ef = SAI / "eventos_fluxos.json"
    if ef.exists():
        e = util.ler_json(ef)
        R["eventos_fluxos"] = e
        T["prec_contador"] = f2(e["correcao"]["precisao"]); T["rev_contador"] = f2(e["correcao"]["revocacao"])
        T["fonte_correcao"] = e["correcao"]["fonte"]
        # incerteza da precisão e da revocação (validação do Artigo 1, mesmo registro usado na correção)
        va = config.ARTIGO1 / "saidas" / "validacao_anotacoes.json"
        if va.exists():
            for r in util.ler_json(va).get("contador", []):
                if r["divisao"] == "teste+validacao" and r["rastreador"] == "deriva" and r["costura"] and r["passo_s"] == 2:
                    T["n_ref_contador"] = str(r["n_ref"])
                    T["prec_contador_ic"] = f"{f2(r['precisao_ic_inf'])}–{f2(r['precisao_ic_sup'])}"
                    T["rev_contador_ic"] = f"{f2(r['revocacao_ic_inf'])}–{f2(r['revocacao_ic_sup'])}"
        T["n_eventos_chuva"] = str(e["n_eventos_chuva"]); T["n_eventos_obs"] = str(e["n_eventos_observados"])
        T["n_eventos_obs_inteiro"] = str(e.get("n_eventos_obs_inteiro", "—"))
        n_int = e.get("n_eventos_obs_inteiro")           # por extenso no texto: "none of the 138 events" (A2-cit1-01)
        T["n_eventos_obs_inteiro_txt"] = "none" if n_int == 0 else ("—" if n_int is None else str(n_int))
        T["evento_dur_mediana_h"] = f2(e.get("evento_dur_mediana_h"), 0)
        # mediana exata 10.35 (média de 10.2 e 10.5): arredondada meio para cima, 10.4 (A2-num4-01)
        T["evento_total_mediana_mm"] = meio_acima(e.get("evento_total_mediana_mm"), 1)        # todos os eventos
        T["evento_secos_mediana_d"] = f2(e.get("evento_secos_mediana_d"), 1)
        T["comp_total_mediana_mm"] = f2(e.get("comp_total_mediana_mm"), 1)            # eventos da composta
        T["limiar_secos_d"] = f2(e.get("limiar_secos_d"), 1)
        c = e.get("composta") or {}
        if c.get("razao") is not None:
            T["comp_n"] = str(c["n_eventos"]); T["comp_taxa_antes"] = f2(c["taxa_antes_h"], 1)
            T["comp_razao"] = f2(c["razao"]); T["comp_razao_ic"] = f"{f2(c['razao_ic'][0])}–{f2(c['razao_ic'][1])}"
            # pico: índice da hora (início da hora) no centro da média móvel de 3 h; + 0,5 h = centro da hora, como a
            # Fig. 4a desenha cada hora (A2-num1-04): 13 -> 13.5 (média das horas 12–15)
            T["comp_pico_h"] = f"{c['pico_h'] + 0.5:g}"
            T["comp_pico_ic"] = f"{c['pico_ic'][0] + 0.5:g}–{c['pico_ic'][1] + 0.5:g}"
        for g, cg in (e.get("composta_grupos") or {}).items():
            if cg.get("razao") is not None:
                T[f"comp_razao_{g}"] = f2(cg["razao"]); T[f"comp_n_{g}"] = str(cg["n_eventos"])
                T[f"comp_razao_{g}_ic"] = f"{f2(cg['razao_ic'][0])}–{f2(cg['razao_ic'][1])}"
        # em porcentagem, como frac_mon (A2-cit2-03): "net flux was 98 % of gross flux"
        T["razao_liquido_bruto"] = pct(e["razao_liquido_bruto"]) if e.get("razao_liquido_bruto") is not None else "—"
        fl = pd.DataFrame(e["fluxos"])
        nomes_v = {"n_total_jus": "Downstream, all classes", "n_total_mon": "Upstream, all classes",
                   "n_plast_jus": "Downstream, plastic"}
        nomes_e = {"todas": "Whole record", "chuvosa": "Rainy season", "seca": "Dry season",
                   "v3_chuvosa": "Framing 3, rainy season", "v3_seca": "Framing 3, dry season",
                   "v2": "Framing 2 (Jun–Jul 2024)", "v3": "Framing 3 (Aug 2024–Jul 2025)",
                   "v4": "Framing 4 (Mar–Apr 2026)", "v5": "Framing 5 (Apr–Jun 2026)"}
        for r in fl.itertuples():
            T[f"fluxo_{r.estacao}_{r.variavel}"] = f"{f2(r.media, 1)} ({f2(r.ic_inf, 1)}–{f2(r.ic_sup, 1)})"
            T[f"dias_{r.estacao}"] = str(r.n_dias)
        # tabela: registro inteiro, cada vista e as duas estações dentro da vista 3 (a única vista com as duas);
        # o contraste de estações no registro inteiro mistura as vistas e fica só no texto, com a ressalva
        tab = fl.pivot_table(index="estacao", columns="variavel", values=["media", "ic_inf", "ic_sup", "n_dias"],
                             aggfunc="first")
        linhas = ["| Period | Days | Downstream, all classes | Upstream, all classes | Downstream, plastic |",
                  "|---|---|---|---|---|"]
        for est_ in ("todas", "v2", "v3", "v4", "v5", "v3_chuvosa", "v3_seca"):
            if est_ not in tab.index:
                continue
            cel = [f"{f2(tab.loc[est_, ('media', v)], 1)} ({f2(tab.loc[est_, ('ic_inf', v)], 1)}–"
                   f"{f2(tab.loc[est_, ('ic_sup', v)], 1)})" for v in ("n_total_jus", "n_total_mon", "n_plast_jus")]
            linhas.append(f"| {nomes_e.get(est_, est_)} | {int(tab.loc[est_, ('n_dias', 'n_total_jus')])} | "
                          + " | ".join(cel) + " |")
        T["TABLE_FLUXOS"] = ("Table: Daily litter fluxes (items per day in the observable daylight hours, 95 % circular "
                             "moving-block bootstrap intervals), corrected for the precision and recall of the counter "
                             "measured in framings 2 and 3; the intervals do not include the uncertainty of precision and "
                             "recall. Days with at least 2 h of observation. Framing 3 is the only framing used for most "
                             "of a year, through both seasons. {#tab:fluxos}\n\n" + "\n".join(linhas))
        ev = SAI / "tabelas" / "eventos.csv"
        if ev.exists():
            d = pd.read_csv(ev, parse_dates=["inicio"])
            d = d[d.horas_obs > 0]
            linhas = ["| Start (local time) | Total (mm) | Peak (mm h⁻¹) | Duration (h) | Antecedent dry period (d) | "
                      "Observed hours | Downstream crossings | In the composite |", "|---|---|---|---|---|---|---|---|"]
            for r in d.itertuples():
                linhas.append(f"| {r.inicio:%Y-%m-%d %H:%M} | {r.total_mm:.1f} | {r.pico_mm_h:.1f} | {r.dur_h:.0f} | "
                              f"{f2(r.dias_secos, 1)} | {r.horas_obs:.1f} | {r.itens} | "
                              f"{'yes' if getattr(r, 'na_composta', False) else 'no'} |")
            T["TABELA_S_EVENTOS"] = ("Table: Rain events of the hourly IFS rainfall series (Open-Meteo) with camera "
                                     "observation between 6 h before and 24 h after their start (threshold 0.2 mm h⁻¹, "
                                     "at least 6 h between events, at least 5 mm per event); observed hours and "
                                     "downstream crossings (not corrected) in that window. {#tab:s_eventos}\n\n"
                                     + "\n".join(linhas))
    # --- modelos de contagem ---
    mr = SAI / "modelo_resumo.json"
    if mr.exists():
        m = util.ler_json(mr)
        R["modelo"] = m
        for v in m["modelos"].values():
            v["rr"] = reescalar_dhdt(v["rr"])
        if m.get("defasagens_jus_total"):
            m["defasagens_jus_total"]["rr"] = reescalar_dhdt(m["defasagens_jus_total"]["rr"])
        T["mod_n_janelas"] = f"{m['n_janelas']:,}"; T["mod_horas"] = f"{m['horas_esforco']:,.0f}"; T["mod_dias"] = f"{m['n_dias']:,}"
        rr = {k: {r["termo"]: r for r in v["rr"]} for k, v in m["modelos"].items()}
        for termo, (chave, rot) in TERMOS.items():
            for k in MODELOS:
                r = rr.get(k, {}).get(termo)
                if r is not None:
                    T[f"rr_{k}_{chave}"] = f2(r["RR"]); T[f"rr_{k}_{chave}_ic"] = ic(r)
                    T[f"p_{k}_{chave}"] = pfmt(r["p"])
        fam = {k: m["modelos"][k].get("familia", "NB2") for k in m["modelos"]}
        # p ajustados por Holm (A2-multi-06): uma família por modelo, com os testes de hipótese que ele tem (9 em cada
        # modelo de jusante: chuva de 3 e 72 h, período seco, interação, maré conjunta, fim de semana, hora conjunta,
        # estação e estação sem chuva; 3 no de montante)
        fam_h = {k: testes_hipotese(m["modelos"][k], rr[k]) for k in m["modelos"]}
        holm_k = {k: dict(zip(f, holm(list(f.values())))) for k, f in fam_h.items()}
        R["holm"] = {k: {t: {"p": p, "p_holm": holm_k[k][t]} for t, p in f.items()} for k, f in fam_h.items()}
        for k, adj in holm_k.items():
            for t, p in adj.items():
                T[f"holm_p_{k}_{t}"] = pfmt(p)
        m_jus = sorted({len(fam_h[k]) for k in ("jus_total", "jus_plastico") if k in fam_h})
        T["holm_m_jus"] = " and ".join(str(x) for x in m_jus) if m_jus else "—"
        T["holm_m_mon"] = str(len(fam_h["mon_total"])) if "mon_total" in fam_h else "—"
        cols = [k for k in MODELOS if k in m["modelos"]]
        linhas = ["| Term | " + " | ".join(f"{MODELOS[k]} | Holm *p*" for k in cols) + " |",
                  "|---|" + "---|---|" * len(cols)]
        for tipo, teste, termo, rot in LINHAS_MODELO:
            cel = []
            for k in cols:
                v = m["modelos"][k]
                if tipo == "conj":
                    t = (v.get("testes") or {}).get(termo)
                    cel.append("—" if t is None else f"χ²({t['gl']}) = {f2(t['chi2'], 1)}, *p* {pfmt(t['p'])}")
                else:
                    r = rr[k].get(termo) if tipo == "rr" else v.get(termo)
                    cel.append("—" if not r else f"{f2(r['RR'])} ({ic(r)})")
                cel.append(pnum(holm_k[k][teste]) if teste in holm_k[k] else "—")
            linhas.append(f"| {rot} | " + " | ".join(cel) + " |")
        # a tabela fica no material suplementar (04/11/2026): legenda sem rótulos do texto principal
        T["TABLE_MODELO"] = (
            "Table: Rate ratios (95 % CI, standard errors clustered by day) of the main terms of the models of litter "
            "crossings per 10-min window (negative binomial for downstream crossings, Poisson for upstream crossings, "
            "whose model has fewer terms), and joint Wald tests of the tidal terms and of the diel harmonics (χ² with "
            "its degrees of freedom and unadjusted *p*). Holm *p*: *p*-values adjusted with Holm's method over the "
            f"hypothesis tests of each model ({T['holm_m_jus']} in each downstream model, {T['holm_m_mon']} in the "
            "upstream model); the rate of change of the tide enters only the joint tidal test, and brightness and "
            "glare are not hypothesis tests. The interaction and the rainy season without the rainfall terms come from "
            "separate models. The tidal and diel cycles are shown in Figs. 2 and 3 of the main text, and all terms, "
            "including the framings, in Table [tab:s_modelos]. {#tab:modelo}\n\n" + "\n".join(linhas))
        for k, v in m["modelos"].items():
            T[f"mod_{k}_n"] = f"{v['n_eventos']:,}"; T[f"mod_{k}_alpha"] = f2(v["alpha"])
            T[f"mod_{k}_familia"] = {"NB2": "negative binomial", "Poisson": "Poisson"}.get(fam[k], fam[k])
            r = v.get("interacao")                 # chuva de 3 h × período seco, modelo à parte
            if r:
                T[f"rr_{k}_interacao"] = f2(r["RR"]); T[f"rr_{k}_interacao_ic"] = ic(r)
                T[f"p_{k}_interacao"] = pfmt(r["p"])
            r = v.get("estacao_sem_chuva")         # efeito total da estação chuvosa (modelo sem os termos de chuva)
            if r:
                T[f"rr_{k}_estacao_total"] = f2(r["RR"]); T[f"rr_{k}_estacao_total_ic"] = ic(r)
                T[f"p_{k}_estacao_total"] = pfmt(r["p"])
            for conj, t in (v.get("testes") or {}).items():          # Wald conjunto (maré; harmônicos da hora)
                T[f"p_{k}_{conj}_conj"] = pfmt(t["p"]); T[f"chi2_{k}_{conj}_conj"] = f2(t["chi2"], 1)
                T[f"gl_{k}_{conj}_conj"] = str(t["gl"])
            for vista in (3, 4, 5):                                 # enquadramentos contra a vista 2
                r = rr[k].get(f"C(vista)[T.{vista}]")
                if r is not None:
                    T[f"rr_{k}_vista{vista}"] = f2(r["RR"]); T[f"rr_{k}_vista{vista}_ic"] = ic(r)
        T["TABELA_S_MODELOS"] = tabela_termos(
            {MODELOS[k]: m["modelos"][k]["rr"] for k in MODELOS if k in m["modelos"]},
            "Rate ratios (95 % CI, standard errors clustered by day) of all terms of the count models of crossings per "
            "10-min window; framings relative to framing 2.", "tab:s_modelos")
        dl = m.get("defasagens_jus_total") or {}
        if dl:
            T["mod_dl_familia"] = {"NB2": "negative binomial", "Poisson": "Poisson"}.get(dl.get("familia"), "—")
            T["mod_dl_alpha"] = f2(dl.get("alpha"))
            T["TABELA_S_DEFASAGENS"] = tabela_termos(
                {"Downstream, all classes": dl["rr"]},
                "Rate ratios (95 % CI, standard errors clustered by day) of all terms of the distributed-lag model of "
                "downstream crossings (all classes); rainfall terms per unit of log(1 + mm) in each window before the "
                "end of the count window.", "tab:s_defasagens")
            # tempo de resposta (defasagens distribuídas, jusante): razão de taxa por log(1 + mm) em cada faixa de horas
            for r in dl.get("rr", []):
                if r["termo"].startswith("np.log1p(era5_") and r["termo"].endswith("h)") and "dias" not in r["termo"]:
                    f = r["termo"][len("np.log1p(era5_"):-1]                       # ex.: 0_1h
                    T[f"dl_rr_{f}"] = f2(r["RR"]); T[f"dl_rr_{f}_ic"] = ic(r)
                    T[f"dl_p_{f}"] = pfmt(r["p"])
        validacao_modelos(m, T, R)          # dispersão, autocorrelação entre dias, erros-padrão por semana (A2-conf-07)
    for nome, col, per, mod in (("mare", "fase_m2", M2_H, "jus_total"), ("hora", "hora", 24.0, "jus_total"),
                                ("mare_mon", "fase_m2", M2_H, "mon_total"), ("hora_mon", "hora", 24.0, "mon_total")):
        r = efeito_ciclico(SAI / "tabelas" / f"efeitos_{mod}_{col}.csv", col, per)
        if r:
            R[f"ciclo_{nome}"] = r
            T[f"ciclo_{nome}_razao"] = f2(r["razao"], 1); T[f"ciclo_{nome}_pico"] = f2(r["pico"], 1)
            T[f"ciclo_{nome}_vale"] = f2(r["vale"], 1)
            if col == "hora":            # hora do dia também como hh:mm local, a 10 min (A2-cit2-06, A2-conf-15)
                for q in ("pico", "vale"):
                    T[f"ciclo_{nome}_{q}_hhmm"] = hhmm(r[q])
    # --- deriva superficial e maré ---
    dr = SAI / "deriva_resumo.json"
    if dr.exists():
        d = {k: v for k, v in util.ler_json(dr).items() if not k.startswith("_")}
        R["deriva"] = d
        if d:
            fp = [v["frac_parado"] for v in d.values()]; fm = [v["frac_montante"] for v in d.values()]
            T["deriva_parado_min"] = pct(min(fp)); T["deriva_parado_max"] = pct(max(fp))
            T["deriva_montante_max"] = pct(max(fm), 1)
    # --- sensibilidade do efeito da estação chuvosa à definição dos meses (04b_sensibilidade_estacao.py) ---
    se = SAI / "sensibilidade_estacao.json"
    if se.exists():
        sd = util.ler_json(se)
        R["sensibilidade_estacao"] = sd
        for nome, x in sd["definicoes"].items():
            k = nome.replace("_", "")
            for rot, suf in (("completo", ""), ("sem_chuva", "_sc")):
                r = x[rot]
                T[f"sens_est_{k}{suf}_rr"] = f2(r["RR"]); T[f"sens_est_{k}{suf}_ic"] = f"{f2(r['ic_inf'])}–{f2(r['ic_sup'])}"
    # --- deriva do fluxo óptico x velocidade das trilhas de lixo (01b_validar_deriva.py, desde 24/11/2026) ---
    dvj = SAI / "deriva_validacao.json"
    if dvj.exists():
        dv = util.ler_json(dvj)
        R["deriva_validacao"] = dv
        pv = {int(k): x for k, x in dv["por_vista"].items()}
        rhos = [x["spearman_rho"] for x in pv.values() if "spearman_rho" in x]
        T["dv_rho_min"] = f2(min(rhos)).replace("-", "−"); T["dv_rho_max"] = f2(max(rhos)).replace("-", "−")
        T["dv_n_janelas"] = f"{dv['todas']['n_janelas']:,}"; T["dv_n_janelas_mov"] = f"{dv['todas']['n_janelas_mov']:,}"
        T["dv_n_trilhas"] = f"{dv['n_trilhas_aceitas']:,}"
        T["dv_frac_deriva_parada"] = pct(dv["todas"]["frac_deriva_parada"], 0)
        T["dv_parada_trilhas_jusante"] = pct(dv["todas"]["frac_trilhas_jusante_quando_deriva_parada"], 0)
        T["dv_frac_mesmo_sinal"] = pct(dv["todas"]["frac_mesmo_sinal"], 0)
        of = [x["mediana_deriva"] for x in pv.values()]
        tr_ = [x["mediana_trilhas_mov"] for x in pv.values()]
        T["dv_of_med_min"] = f"{min(of):.1f}"; T["dv_of_med_max"] = f"{max(of):.1f}"
        T["dv_tr_med_min"] = f"{min(tr_):.0f}"; T["dv_tr_med_max"] = f"{max(tr_):.0f}"
        meds = [x["mediana_trilhas_mov_todas"] for x in pv.values()]
        T["tr_vel_min"] = f"{min(meds):.0f}"; T["tr_vel_max"] = f"{max(meds):.0f}"
        par = [x["frac_trilhas_paradas"] for x in pv.values()]
        T["tr_parada_min"] = pct(min(par), 0); T["tr_parada_max"] = pct(max(par), 0)
        mon = [x["frac_trilhas_montante_todas"] for x in pv.values()]
        T["tr_mon_min"] = pct(min(mon), 1); T["tr_mon_max"] = pct(max(mon), 1)
        T["tr_mon_total"] = pct(dv["frac_trilhas_montante"], 1); T["tr_parada_total"] = pct(dv["frac_trilhas_paradas"], 0)
        for v, x in pv.items():
            if "fase_trilhas_min" in x:
                T[f"tr_f{v}_fase_min"] = f"{x['fase_trilhas_min']:.0f}"; T[f"tr_f{v}_fase_max"] = f"{x['fase_trilhas_max']:.0f}"
                T[f"tr_f{v}_h_min"] = f"{x['fase_h_trilhas_min']:g}"; T[f"tr_f{v}_h_max"] = f"{x['fase_h_trilhas_max']:g}"
            if x.get("fase_frac_montante_max") is not None:
                T[f"tr_f{v}_mon_fase_max"] = pct(x["fase_frac_montante_max"], 0)
                T[f"tr_f{v}_h_mon_fase_max"] = f"{x['fase_h_frac_montante_max']:g}"
            if x.get("fase_razao_max_min") is not None:
                T[f"tr_f{v}_fase_razao"] = f"{x['fase_razao_max_min']:.1f}"
            if x.get("fase_frac_parada_max") is not None:
                T[f"tr_f{v}_parada_fase_max"] = pct(x["fase_frac_parada_max"], 0)
                T[f"tr_f{v}_h_parada_fase_max"] = f"{x['fase_h_frac_parada_max']:g}"
        # variação entre os 12 bins da fase (todas as vistas) e testes da fase da M2 (01b: seno e cosseno, Wald
        # conjunto, erros agrupados por dia) da velocidade das trilhas em movimento e das frações paradas e para
        # montante; o menor p de todos os testes resume "nenhum efeito detectável"
        rz = [x["fase_razao_max_min"] for x in pv.values() if x.get("fase_razao_max_min")]
        if rz:
            T["tr_fase_razao_min"] = f"{min(rz):.1f}"; T["tr_fase_razao_max"] = f"{max(rz):.1f}"
        ps = [x[t]["p"] for x in pv.values() for t in ("teste_fase_velocidade", "teste_fase_parada", "teste_fase_montante")
              if isinstance(x.get(t), dict) and "p" in x[t]]
        if ps:
            T["tr_fase_p_min"] = f"{min(ps):.2f}"; T["tr_fase_n_testes"] = str(len(ps))
        pvel = [x["teste_fase_velocidade"]["p"] for x in pv.values() if "p" in x.get("teste_fase_velocidade", {})]
        if pvel:
            T["tr_fase_vel_p_min"] = f"{min(pvel):.2f}"; T["tr_fase_vel_p_max"] = f"{max(pvel):.2f}"
        T["tr_mon_fase_max"] = pct(max(x.get("fase_frac_montante_max", 0) for x in pv.values()), 0)
        # comparação deriva x trilhas (SI S5)
        T["dv_n_trilhas_janelas"] = f"{dv['todas']['n_trilhas']:,}"
        rt = [x["spearman_rho_todas"] for x in pv.values() if "spearman_rho_todas" in x]
        T["dv_rho_todas_min"] = f2(min(rt)).replace("-", "−"); T["dv_rho_todas_max"] = f2(max(rt)).replace("-", "−")
        pos = [x["spearman_p"] for x in pv.values() if x.get("spearman_rho", -1) > 0]
        T["dv_rho_pos_p"] = f2(max(pos)) if pos else "—"
        rzm = [x["razao_medianas"] for x in pv.values() if x.get("razao_medianas")]
        T["dv_razao_min"] = f"{min(rzm):.1f}"; T["dv_razao_max"] = f"{max(rzm):.0f}"
        T["dv_vista_razao_min"] = str(min((k for k in pv if pv[k].get("razao_medianas")), key=lambda k: pv[k]["razao_medianas"]))
    # --- chuva: IFS (colunas era5) x INMET e índice da câmera ---
    cc = SAI / "chuva_camera.json"
    if cc.exists():
        c = util.ler_json(cc)
        R["chuva_camera"] = c
        for k in ("r_pearson_log1p", "rho_spearman", "rho_camera_inmet", "auc_camera"):
            if c.get(k) is not None:
                T[f"chuva_{k}"] = f2(c[k])
        for k in ("sensibilidade_era5", "especificidade_era5"):      # frações das horas: em % (A2-cit2-03)
            if c.get(k) is not None:
                T[f"chuva_{k}"] = pct(c[k])
        if c.get("total_era5_mm"):
            T["chuva_total_era5"] = f"{c['total_era5_mm']:.0f}"; T["chuva_total_inmet"] = f"{c['total_inmet_mm']:.0f}"
        T["chuva_n_horas"] = f"{c.get('n_horas_era5_inmet', 0):,}"; T["chuva_n_horas_camera"] = f"{c.get('n_horas_camera_inmet', 0):,}"
        if c.get("n_horas_chuvosas") is not None:          # horas da câmera com chuva (>= 0,2 mm/h) na estação
            T["chuva_n_horas_chuvosas"] = f"{c['n_horas_chuvosas']:,}"
        if c.get("defasagem_era5_h") is not None:          # defasagem de máxima correlação (+ = IFS atrasado)
            T["chuva_defasagem_era5_h"] = str(c["defasagem_era5_h"])
            T["chuva_r_defasagem_era5"] = f2(c["r_defasagem_era5"]); T["chuva_r_defasagem_0"] = f2(c["r_defasagem_0"])
        if c.get("periodo_inmet"):                           # primeira hora da estação que coincide com o IFS
            ti = pd.Timestamp(c["periodo_inmet"][0])
            T["inmet_inicio"] = f"{ti.day} {MESES_EN[ti.month - 1]} {ti.year}"
    # --- versões do Python e dos pacotes (Métodos, A2-conf-03) ---
    versoes(T, R)
    util.salvar_json(R, SAI / "resultados_artigo2.json")
    util.salvar_json(T, SAI / "resultados_artigo2_texto.json")
    print(f"{len(T)} chaves de texto")


if __name__ == "__main__":
    main()
