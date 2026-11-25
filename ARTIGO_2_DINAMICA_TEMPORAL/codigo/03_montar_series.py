"""Monta a série de análise do Artigo 2 (janelas de 10 min) com as covariáveis externas.

Entrada: DADOS/series/serie_10min.parquet (``python -m cavouco.series``: contagens por classe e
sentido, esforço e covariáveis de imagem) e DADOS/externos (INMET A301, ECMWF IFS pelo Open-Meteo, maré prevista,
feriados). Acrescenta:

- chuva por janela (INMET A301 quando disponível, 2026; IFS sempre, nas colunas era5), distribuída
  uniformemente dentro da hora, e acumulados antecedentes de 1, 3, 6, 24 e 72 h e período seco
  antecedente em dias (entre o evento de chuva anterior e o atual; ver ``periodo_seco``);
- maré prevista (altura, derivada, horas desde a preamar, amplitude do dia) e a fase da
  componente M2 (período de 12,42 h);
- calendário: hora local, dia da semana, fim de semana/feriado, mês, estação chuvosa (abr–ago),
  ano.

Saída: DADOS/series/serie_10min_analise.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, estatistica as est  # noqa: E402

EXT = config.DADOS / "externos"
M2_H = 12.4206012


def chuva_10min(df_h: pd.DataFrame, col: str) -> pd.Series:
    s = df_h.set_index("inicio_hora")[col].astype(float)
    s = s[~s.index.duplicated()].sort_index()
    idx = pd.date_range(s.index.min(), s.index.max() + pd.Timedelta(minutes=50), freq="10min")
    return (s.reindex(idx, method="ffill", limit=5) / 6.0).rename(col)


def acumulados(s10: pd.Series, prefixo: str) -> pd.DataFrame:
    out = {}
    for h in (1, 3, 6, 24, 72):
        # chuva nas h horas ANTERIORES ao fim da janela (inclui a própria janela)
        out[f"{prefixo}_{h}h"] = s10.rolling(f"{h}h", min_periods=1).sum()
    out[f"{prefixo}_dias_secos"] = periodo_seco(s10)
    return pd.DataFrame(out)


def periodo_seco(s10: pd.Series, depois_h: int = 6) -> pd.Series:
    """Período seco antecedente (dias), com os eventos de chuva do 05_eventos_fluxos.py (0,2 mm/h, intervalo seco de
    6 h, total >= 5 mm): durante um evento e até ``depois_h`` depois do fim, o intervalo entre o fim do evento
    anterior e o início deste; fora dos eventos, o tempo desde o fim do último. (A regra anterior, dias sem >= 1 mm,
    não serve com a série do IFS, que dá >= 1 mm em 77 % dos dias; e até 03/11/2026 a conta dela dava 0 em toda janela.)"""
    ev = est.eventos_chuva(s10.resample("1h").sum(), limiar_mm_h=0.2, seco_h=6, total_min=5.0)
    if ev.empty:
        return pd.Series(np.nan, index=s10.index)
    ini, fim = ev.inicio.to_numpy(), ev.fim.to_numpy()
    t = s10.index.to_numpy()
    k = np.searchsorted(ini, t, side="right") - 1                  # último evento iniciado até t
    kk = np.clip(k, 0, None)
    no_evento = (k >= 0) & (t < fim[kk] + np.timedelta64(depois_h, "h"))
    antes = np.where(kk >= 1, ini[kk] - fim[np.clip(kk - 1, 0, None)], np.timedelta64("NaT"))
    desde = t - fim[kk]
    dias = np.where(no_evento, antes, desde) / np.timedelta64(1, "D")
    return pd.Series(np.where(k >= 0, dias, np.nan), index=s10.index)


def main():
    s = pd.read_parquet(config.DADOS / "series" / "serie_10min.parquet").set_index("bin").sort_index()
    era = pd.read_csv(EXT / "era5_openmeteo_horario.csv", parse_dates=["inicio_hora"])
    c_era = chuva_10min(era, "chuva_era5_mm")
    s = s.join(c_era).join(acumulados(c_era, "era5"))
    a301 = EXT / "inmet_a301_horario.csv"
    if a301.exists():
        inm = pd.read_csv(a301, parse_dates=["inicio_hora"])
        c_inm = chuva_10min(inm, "chuva_mm").rename("chuva_inmet_mm")
        s = s.join(c_inm).join(acumulados(c_inm, "inmet"))
        s = s.join(inm.set_index("inicio_hora")[["vento_ms", "vento_dir"]].resample("10min").ffill(limit=5))
    mare = pd.read_csv(EXT / "mare_prevista_recife_10min.csv", parse_dates=["instante"]).set_index("instante")
    s = s.join(mare)
    t_h = (s.index - pd.Timestamp("2024-01-01")) / pd.Timedelta(hours=1)
    # fase da M2 referida às preamares previstas (0 = preamar)
    s["fase_m2"] = (2 * np.pi * (s.h_desde_preamar / M2_H)) % (2 * np.pi)
    s["hora"] = s.index.hour + s.index.minute / 60
    s["dia_semana"] = s.index.dayofweek
    fer = pd.read_csv(EXT / "feriados_recife.csv", parse_dates=["data"])
    s["feriado"] = s.index.normalize().isin(fer.data)
    s["fim_semana_feriado"] = (s.dia_semana >= 5) | s.feriado
    s["mes"] = s.index.month
    s["chuvosa"] = s.mes.between(4, 8)
    s["ano"] = s.index.year
    s["dia"] = s.index.normalize()
    s["t_h"] = t_h
    s.reset_index(names="bin").to_parquet(config.DADOS / "series" / "serie_10min_analise.parquet", index=False)
    print(f"{len(s)} janelas; esforço {s.esforco_min.sum() / 60:.0f} h; colunas: {list(s.columns)}")


if __name__ == "__main__":
    main()
