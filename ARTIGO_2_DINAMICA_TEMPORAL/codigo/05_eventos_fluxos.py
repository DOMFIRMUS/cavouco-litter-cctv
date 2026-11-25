"""Eventos de chuva, histerese e fluxos do Artigo 2.

1. Eventos: série horária de chuva (ECMWF IFS pelo Open-Meteo, colunas era5; INMET em 2026 como sensibilidade) separada em eventos
   independentes (limiar 0,2 mm/h, intervalo seco de 6 h, total >= 5 mm). Resposta composta
   (superposição de épocas) da taxa de cruzamentos para jusante de −6 h a +24 h do início dos
   eventos: em cada hora relativa, itens e esforço somados nos eventos observados naquela hora,
   com intervalo por bootstrap dos eventos; razão entre a taxa nas 12 h depois do início e nas
   6 h antes, hora do pico e a mesma razão em metades dos eventos por chuva total e por dias secos
   antecedentes (H1 na escala do evento). A curva M(V) de primeira lavagem por evento
   (Bertrand-Krajewski et al., 1998), prevista no plano, exige eventos observados do início a 3 h
   depois do fim; a câmera só vê de dia e os eventos da série do IFS duram em média mais de um dia, então
   nenhum evento se qualifica (03/11/2026): o script só conta esses eventos.
2. Fluxos: taxa diária média (itens/dia nas horas observáveis) por sentido e estação, com
   intervalo por bootstrap em blocos de 7 dias e correção pela precisão/revocação das contagens
   validadas (saidas do Artigo 1, se existirem); fluxo bruto (jus + mon) x líquido (jus − mon).

Saídas: saidas/tabelas/eventos.csv, resposta_eventos.csv, fluxos.csv e saidas/eventos_fluxos.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, estatistica as est, sol, util  # noqa: E402

SAIDAS = config.ARTIGO2 / "saidas"


def correcao_contador() -> tuple[float, float, str]:
    """Precisão e revocação dos cruzamentos no rastreador e passo do acervo (deriva, com costura, 2 s), da validação
    do Artigo 1 com as anotações do PROSHEA (vídeos de teste + validação); a validação manual, se existir, prevalece."""
    arq = config.ARTIGO1 / "saidas" / "validacao_resumo.json"
    if arq.exists():
        for r in util.ler_json(arq).get("comparacao", []):
            if r["rastreador"] == "deriva" and r["costura"] and r["passo_s"] == 2 and r.get("n_manual", 0) >= 20:
                return float(r["precisao"]), float(r["revocacao"]), "validação manual (Artigo 1)"
    arq = config.ARTIGO1 / "saidas" / "validacao_anotacoes.json"
    if arq.exists():
        for r in util.ler_json(arq).get("contador", []):
            if (r["divisao"] == "teste+validacao" and r["rastreador"] == "deriva" and r["costura"]
                    and r["passo_s"] == 2):
                return float(r["precisao"]), float(r["revocacao"]), "anotações do PROSHEA, vídeos de teste e validação (Artigo 1)"
    return 1.0, 1.0, "sem correção (validação pendente)"


ANTES_H, DEPOIS_H, RESPOSTA_H = 6, 24, 12


REL = np.arange(-ANTES_H, DEPOIS_H)


def _janela(h: pd.DataFrame, inicio, col: str = "n_total_jus"):
    """Itens e minutos observados por hora relativa ao início do evento; None se o evento não tem ao menos 1 h
    observada antes do início e 1 h nas RESPOSTA_H horas seguintes."""
    seg = h.reindex(inicio + pd.to_timedelta(REL, unit="h"))
    m = seg.esforco_min.fillna(0).to_numpy()
    if m[:ANTES_H].sum() >= 60 and m[ANTES_H:ANTES_H + RESPOSTA_H].sum() >= 60:
        return seg[col].fillna(0).to_numpy(), m
    return None


def composta(h: pd.DataFrame, ev: pd.DataFrame, col: str = "n_total_jus", n_boot: int = 2000) -> tuple[pd.DataFrame, dict]:
    """Resposta composta ao início dos eventos: itens/h em cada hora relativa (−ANTES_H a +DEPOIS_H), somando itens
    e esforço dos eventos observados naquela hora. Só entram eventos com observação antes e depois do início
    (``_janela``), para que a razão depois/antes compare os mesmos eventos. IC de 95 % por bootstrap dos eventos."""
    rel = REL
    jan = [j for j in (_janela(h, e.inicio, col) for e in ev.itertuples()) if j is not None]
    n, esf = [j[0] for j in jan], [j[1] for j in jan]
    if len(n) < 5:
        return pd.DataFrame(), {"n_eventos": len(n)}
    n, esf = np.array(n), np.array(esf)

    def resumir(nn, ee):
        taxa = nn.sum(0) / np.maximum(ee.sum(0) / 60, 1e-9)
        antes = nn[:, :ANTES_H].sum() / (ee[:, :ANTES_H].sum() / 60)
        depois = nn[:, ANTES_H:ANTES_H + RESPOSTA_H].sum() / (ee[:, ANTES_H:ANTES_H + RESPOSTA_H].sum() / 60)
        suave = np.convolve(taxa[ANTES_H:], np.ones(3) / 3, mode="same")      # média móvel de 3 h
        return taxa, depois / antes if antes > 0 else np.nan, int(np.argmax(suave))

    taxa, razao, pico = resumir(n, esf)
    rng = np.random.default_rng(config.SEMENTE)
    boot = [resumir(n[i], esf[i]) for i in (rng.integers(0, len(n), len(n)) for _ in range(n_boot))]
    tb = np.array([b[0] for b in boot]); rb = np.array([b[1] for b in boot]); pb = np.array([b[2] for b in boot])
    tab = pd.DataFrame({"rel_h": rel, "itens": n.sum(0).astype(int), "esforco_h": esf.sum(0) / 60,
                        "eventos": (esf > 0).sum(0), "taxa_h": taxa,
                        "ic_inf": np.nanpercentile(tb, 2.5, axis=0), "ic_sup": np.nanpercentile(tb, 97.5, axis=0)})
    resumo = {"n_eventos": int(len(n)), "taxa_antes_h": float(n[:, :ANTES_H].sum() / (esf[:, :ANTES_H].sum() / 60)),
              "razao": float(razao), "razao_ic": [float(np.nanpercentile(rb, 2.5)), float(np.nanpercentile(rb, 97.5))],
              "pico_h": pico, "pico_ic": [int(np.floor(np.percentile(pb, 2.5))), int(np.ceil(np.percentile(pb, 97.5)))]}
    return tab, resumo


def main():
    util.baixar_prioridade()
    s = pd.read_parquet(config.DADOS / "series" / "serie_10min_analise.parquet").set_index("bin").sort_index()
    s = s[s.esforco_min > 0]
    h = s.resample("1h").agg({"n_total_jus": "sum", "n_total_mon": "sum", "n_plast_jus": "sum", "esforco_min": "sum",
                              "chuva_era5_mm": "sum"})
    era = pd.read_csv(config.DADOS / "externos" / "era5_openmeteo_horario.csv", parse_dates=["inicio_hora"])
    chuva_h = era.set_index("inicio_hora").chuva_era5_mm.sort_index()
    ev = est.eventos_chuva(chuva_h, limiar_mm_h=0.2, seco_h=6, total_min=5.0)
    # período seco antecedente (dias entre o fim do evento anterior e o início deste; como em 03_montar_series.py)
    ev["dias_secos"] = (ev.inicio - ev.fim.shift(1)).dt.total_seconds() / 86400
    linhas = []
    for e in ev.itertuples():
        seg = h.reindex(pd.date_range(e.inicio - pd.Timedelta(hours=ANTES_H), e.inicio + pd.Timedelta(hours=DEPOIS_H),
                                      freq="h", inclusive="left"))
        # condição da curva M(V) por evento: toda hora do início a 3 h depois do fim observada (>= 45 min)
        jan = h.esforco_min.reindex(pd.date_range(e.inicio, e.fim + pd.Timedelta(hours=3), freq="h", inclusive="left"))
        linhas.append({"inicio": e.inicio, "total_mm": e.total_mm, "pico_mm_h": e.pico_mm_h, "dur_h": e.dur_h,
                       "dias_secos": e.dias_secos, "horas_obs": seg.esforco_min.fillna(0).sum() / 60,
                       "itens": int(seg.n_total_jus.fillna(0).sum()),
                       "obs_inteiro": bool((jan.fillna(0) >= 45).all()),
                       "na_composta": _janela(h, e.inicio) is not None})
    eventos = pd.DataFrame(linhas)
    resp, comp = composta(h, ev)
    # H1 na escala do evento: a mesma razão nas metades dos eventos da composta (chuva total; período seco)
    el = ev[[_janela(h, t) is not None for t in ev.inicio]]
    lim_mm = float(el.total_mm.median()); lim_secos = float(el.dias_secos.median())
    grupos = {"chuva_maior": el.total_mm >= lim_mm, "chuva_menor": el.total_mm < lim_mm,
              "secos_longo": el.dias_secos >= lim_secos, "secos_curto": el.dias_secos < lim_secos}
    comp_grupos = {g: composta(h, el[m])[1] for g, m in grupos.items()}
    prec, rev, fonte = correcao_contador()
    s_d = s.resample("D").agg({"n_total_jus": "sum", "n_total_mon": "sum", "n_plast_jus": "sum", "esforco_min": "sum",
                               "chuvosa": "max", "vista": "max"})
    s_d = s_d[s_d.esforco_min >= 120].copy()
    s_d["chuvosa"] = s_d.chuvosa.fillna(0).astype(bool)        # o resample devolve 0/1 em float
    # horas observáveis de cada dia: do nascer + 20 min ao pôr do sol − 20 min (mesmo critério do processamento)
    horas_dia = pd.Series([(lambda np_: (np_[1] - np_[0]).total_seconds() / 3600 - 40 / 60)(sol.nascer_por(d.date()))
                           for d in s_d.index], index=s_d.index)
    fluxos = []
    # as vistas 2 e 5 só foram usadas na estação chuvosa: o contraste entre estações dentro da vista 3 (ago/2024 a
    # jul/2025, as duas estações) não se mistura com a diferença entre vistas
    # por vista: o detector e a validação do contador (Artigo 1) só têm gravações de 2024 nas vistas 2 e 3, e a
    # eficiência de detecção pode mudar de uma vista para outra
    v3 = s_d.vista == 3
    grupos_f = [("todas", s_d), ("chuvosa", s_d[s_d.chuvosa]), ("seca", s_d[~s_d.chuvosa]),
                ("v3_chuvosa", s_d[v3 & s_d.chuvosa]), ("v3_seca", s_d[v3 & ~s_d.chuvosa])]
    grupos_f += [(f"v{int(v)}", s_d[s_d.vista == v]) for v in sorted(s_d.vista.dropna().unique())]
    for nome, sub in grupos_f:
        for col in ("n_total_jus", "n_total_mon", "n_plast_jus"):
            r = est.total_bootstrap(sub, col, "esforco_min", horas_dia, precisao=prec, revocacao=rev,
                                    semente=config.SEMENTE)
            fluxos.append({"estacao": nome, "variavel": col, **r})
    fl = pd.DataFrame(fluxos)
    bruto = (s.n_total_jus.sum() + s.n_total_mon.sum()); liquido = (s.n_total_jus.sum() - s.n_total_mon.sum())
    (SAIDAS / "tabelas").mkdir(parents=True, exist_ok=True)
    eventos.to_csv(SAIDAS / "tabelas" / "eventos.csv", index=False)
    resp.to_csv(SAIDAS / "tabelas" / "resposta_eventos.csv", index=False)
    fl.to_csv(SAIDAS / "tabelas" / "fluxos.csv", index=False)
    util.salvar_json({"n_eventos_chuva": int(len(ev)), "n_eventos_observados": int((eventos.horas_obs > 0).sum()),
                      "n_eventos_obs_inteiro": int(eventos.obs_inteiro.sum()),
                      "evento_dur_mediana_h": float(ev.dur_h.median()),
                      "evento_total_mediana_mm": float(ev.total_mm.median()),            # todos os eventos
                      "evento_secos_mediana_d": float(ev.dias_secos.median()),
                      "comp_total_mediana_mm": lim_mm, "limiar_secos_d": lim_secos,     # medianas dos da composta
                      "composta": comp, "composta_grupos": comp_grupos,
                      "correcao": {"precisao": prec, "revocacao": rev, "fonte": fonte},
                      "fluxo_bruto": int(bruto), "fluxo_liquido": int(liquido),
                      "razao_liquido_bruto": float(liquido / bruto) if bruto else None,
                      "fluxos": fl.to_dict(orient="records")}, SAIDAS / "eventos_fluxos.json")
    if len(eventos):
        print(eventos.describe().round(2).to_string())
    print("composta:", comp)
    for g, c in comp_grupos.items():
        print(g, c)
    print(fl.round(2).to_string())


if __name__ == "__main__":
    main()
