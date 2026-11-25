"""Dados externos do Artigo 2: chuva, vento, maré prevista e feriados.

- Chuva e meteorologia horárias da estação automática INMET A301 (Recife),
  dos arquivos anuais públicos (https://portal.inmet.gov.br/dadoshistoricos);
  horário UTC no arquivo, convertido para a hora local (UTC−3).
- Precipitação horária do modelo ECMWF IFS (~9 km) pela API histórica do
  Open-Meteo (também vento a 10 m e pressão, não usados), como série sem falhas;
  NÃO é a reanálise ERA5, apesar do nome era5 nas funções, arquivos e colunas
  (ver ``era5_openmeteo``).
- Maré astronômica do Porto do Recife: não há marégrafo do Recife com dados
  recentes em base aberta (o registro horário UHSLC/JASL id 712 cobre
  1955–1968). As constantes harmônicas são ajustadas com UTide a esse
  registro e a maré é prevista para 2024–2026 (amplitudes e fases das
  componentes astronômicas são estáveis em décadas; as correções nodais são
  aplicadas pelo UTide). A previsão é conferida com o nível medido na câmera.
- Feriados nacionais, de Pernambuco e do Recife.

Uso:  python -m cavouco.externos   (baixa o que faltar e grava DADOS/externos/*.csv)
"""
from __future__ import annotations

import io
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config

DEST = config.DADOS / "externos"
CACHE = config.TRABALHO / "externos_brutos"
UA = {"User-Agent": "cavouco-pesquisa/1.0 (UFPE)"}


def _baixar(url: str, destino: Path) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.exists() and destino.stat().st_size > 0:
        return destino
    r = requests.get(url, headers=UA, timeout=600, stream=True)
    r.raise_for_status()
    tmp = destino.with_suffix(destino.suffix + ".part")
    with open(tmp, "wb") as fh:
        for bloco in r.iter_content(1 << 20):
            fh.write(bloco)
    tmp.replace(destino)
    return destino


# --- INMET -----------------------------------------------------------------
def inmet_a301(anos=(2024, 2025, 2026)) -> pd.DataFrame:
    partes, meta = [], {}
    for ano in anos:
        z = _baixar(f"https://portal.inmet.gov.br/uploads/dadoshistoricos/{ano}.zip", CACHE / "inmet" / f"{ano}.zip")
        with zipfile.ZipFile(z) as zf:
            # a A301 não consta nos arquivos de 2024 e 2025; no de 2026 há versões parciais: usa a maior
            nomes = sorted((n for n in zf.namelist() if "A301" in n.upper()), key=lambda n: zf.getinfo(n).file_size)
            if not nomes:
                continue
            bruto = zf.read(nomes[-1]).decode("latin-1")
        linhas = bruto.splitlines()
        for ln in linhas[:8]:
            if ":" in ln or ";" in ln:
                k, _, v = ln.partition(";")
                meta[k.strip().rstrip(":")] = v.strip()
        df = pd.read_csv(io.StringIO("\n".join(linhas[8:])), sep=";", decimal=",", na_values=["-9999", ""])
        partes.append(df)
    df = pd.concat(partes, ignore_index=True)
    cols = {c: c.upper() for c in df.columns}
    df = df.rename(columns=cols)
    cdata = next(c for c in df.columns if c.startswith("DATA"))
    chora = next(c for c in df.columns if c.startswith("HORA"))
    hora = df[chora].astype(str).str.extract(r"(\d{2})(\d{2})?")[0].astype(int)
    t_utc = pd.to_datetime(df[cdata].astype(str).str.replace("/", "-"), format="%Y-%m-%d") + pd.to_timedelta(hora, unit="h")
    # o valor da hora H refere-se ao intervalo (H-1, H] UTC; converte para hora local e rotula pelo início
    t_loc = t_utc - pd.Timedelta(hours=3) - pd.Timedelta(hours=1)

    def col(prefixo):
        c = [x for x in df.columns if x.startswith(prefixo)]
        return pd.to_numeric(df[c[0]], errors="coerce") if c else np.nan
    out = pd.DataFrame({
        "inicio_hora": t_loc,
        "chuva_mm": col("PRECIPITA"),
        "temp_c": col("TEMPERATURA DO AR - BULBO SECO"),
        "umid_pct": col("UMIDADE RELATIVA DO AR, HORARIA"),
        "vento_ms": col("VENTO, VELOCIDADE HORARIA"),
        "vento_dir": col("VENTO, DIRE"),
        "pressao_hpa": col("PRESSAO ATMOSFERICA AO NIVEL DA ESTACAO, HORARIA"),
    }).sort_values("inicio_hora").drop_duplicates("inicio_hora")
    out.attrs["meta"] = meta
    return out


# --- Open-Meteo (ECMWF IFS) ------------------------------------------------
def era5_openmeteo(inicio="2024-03-01", fim="2026-06-30") -> pd.DataFrame:
    """Chuva horária do ECMWF IFS (~9 km) pela API histórica do Open-Meteo. O nome (era5_...) ficou do plano
    original: a série NÃO é a reanálise ERA5.

    O arquivo em cache foi baixado em 25/10/2026 sem o parâmetro models=, isto é, com o padrão do Open-Meteo
    (best_match). A API devolveu o ponto de grade 8,0492° S, 34,9231° W, e a precipitação desse arquivo é igual, hora a
    hora, à de models=ecmwf_ifs (20.448 de 20.448 h, 3.644,5 mm; conferido em 18/11/2026). Já models=era5 devolve a
    célula de 8,0° S, 35,0° W e outros valores (2.482,3 mm; iguais em só 9.962 h). Por isso a consulta pede
    models=ecmwf_ifs explicitamente. O nome do arquivo em cache não mudou: ``_baixar`` continua usando o de 25/10/2026
    e nada é baixado de novo (apagar o cache baixaria a série do IFS como está hoje no Open-Meteo)."""
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude=%.4f&longitude=%.4f&start_date=%s&end_date=%s"
           "&hourly=precipitation,wind_speed_10m,wind_direction_10m,pressure_msl&models=ecmwf_ifs&wind_speed_unit=ms"
           "&timezone=America%%2FRecife&format=csv") % (config.LATITUDE, config.LONGITUDE, inicio, fim)
    arq = _baixar(url, CACHE / "openmeteo" / f"era5_{inicio}_{fim}.csv")   # cache de 25/10/2026 (= best_match = IFS)
    txt = arq.read_text(encoding="utf-8").splitlines()
    i = next(k for k, ln in enumerate(txt) if ln.startswith("time"))
    df = pd.read_csv(io.StringIO("\n".join(txt[i:])))
    df.columns = ["fim_hora", "chuva_era5_mm", "vento_era5_ms", "vento_era5_dir", "pressao_era5_hpa"]
    t = pd.to_datetime(df.fim_hora)
    df.insert(0, "inicio_hora", t - pd.Timedelta(hours=1))   # precipitação = soma da hora anterior
    return df.drop(columns="fim_hora")


# --- Maré ------------------------------------------------------------------
def uhslc_recife() -> pd.Series:
    arq = _baixar("https://uhslc.soest.hawaii.edu/data/csv/rqds/atlantic/hourly/h712a.csv",
                  CACHE / "uhslc" / "h712a.csv")
    df = pd.read_csv(arq, header=None, names=["ano", "mes", "dia", "hora", "nivel_mm"])
    df = df[df.nivel_mm > -32000]
    t = pd.to_datetime(dict(year=df.ano, month=df.mes, day=df.dia, hour=df.hora))  # GMT
    return pd.Series(df.nivel_mm.values / 1000.0, index=t, name="nivel_m")


CONSTITUINTES = ["SA", "SSA", "MM", "MSF", "MF", "Q1", "O1", "NO1", "P1", "K1", "J1", "OO1", "2N2", "MU2", "N2",
                 "NU2", "M2", "L2", "T2", "S2", "K2", "MO3", "M3", "MK3", "MN4", "M4", "MS4", "S4", "M6", "2MS6"]


def ajustar_mare(serie_gmt: pd.Series, constituintes=CONSTITUINTES):
    """Constantes harmônicas por mínimos quadrados (UTide) para um conjunto padrão de 30 componentes.

    A seleção automática do UTide para 14 anos de registro horário resolve
    centenas de componentes e não cabe na memória; as 30 componentes acima
    explicam a maré astronômica de um porto de mesomaré semidiurna.
    """
    import utide
    t = serie_gmt.index
    # o IC "linear" do UTide monta matrizes (n × ~4500) que não cabem na memória para 14 anos;
    # a incerteza é estimada pela dispersão entre ajustes anuais (``constantes_por_ano``)
    coef = utide.solve(t.to_numpy(), serie_gmt.to_numpy(), lat=config.LATITUDE, method="ols",
                       conf_int="none", trend=False, nodal=True, constit=list(constituintes), verbose=False)
    return coef


def constantes_por_ano(serie_gmt: pd.Series, constituintes=CONSTITUINTES, min_horas: int = 8000) -> pd.DataFrame:
    """Amplitude e fase de cada componente ajustadas ano a ano (anos com >= ``min_horas`` horas)."""
    import utide
    linhas = []
    for ano, s in serie_gmt.groupby(serie_gmt.index.year):
        if len(s) < min_horas:
            continue
        c = utide.solve(s.index.to_numpy(), s.to_numpy(), lat=config.LATITUDE, method="ols", conf_int="none",
                        trend=False, nodal=True, constit=list(constituintes), verbose=False)
        linhas += [{"ano": ano, "componente": n, "amplitude_m": a, "fase_graus": g} for n, a, g in zip(c.name, c.A, c.g)]
    return pd.DataFrame(linhas)


def prever_mare(coef, inicio="2024-03-01", fim="2026-07-01", passo_min=10) -> pd.DataFrame:
    import utide
    t_loc = pd.date_range(inicio, fim, freq=f"{passo_min}min", inclusive="left")
    t_gmt = t_loc + pd.Timedelta(hours=3)
    p = utide.reconstruct(t_gmt.to_numpy(), coef, verbose=False)
    h = p.h - np.nanmean(p.h)
    df = pd.DataFrame({"instante": t_loc, "mare_m": h})
    dh = np.gradient(h) / (passo_min / 60.0)
    df["mare_dhdt_m_h"] = dh
    # fase: horas desde a última preamar; amplitude diária (sizígia/quadratura)
    pre = (np.r_[False, (h[1:-1] > h[:-2]) & (h[1:-1] >= h[2:]), False])
    t_pre = df.instante.where(pre).ffill()
    df["h_desde_preamar"] = (df.instante - t_pre).dt.total_seconds() / 3600
    dia = df.instante.dt.floor("D")
    df["amplitude_dia_m"] = df.groupby(dia).mare_m.transform(lambda x: x.max() - x.min())
    return df


# --- Feriados --------------------------------------------------------------
def _pascoa(a: int) -> date:
    g = a % 19; c = a // 100; h = (c - c // 4 - (8 * c + 13) // 25 + 19 * g + 15) % 30
    i = h - (h // 28) * (1 - (h // 28) * (29 // (h + 1)) * ((21 - g) // 11))
    j = (a + a // 4 + i + 2 - c + c // 4) % 7
    m = 3 + (i - j + 40) // 44; d = i - j + 28 - 31 * (m // 4)
    return date(a, m, d)


def feriados(anos=(2024, 2025, 2026)) -> pd.DataFrame:
    """Feriados nacionais, estaduais (PE) e municipais (Recife), mais carnaval e Sexta-Feira Santa."""
    lin = []
    for a in anos:
        p = _pascoa(a)
        fixos = {(1, 1): "Confraternização Universal", (3, 6): "Data Magna de Pernambuco (Revolução de 1817)",
                 (4, 21): "Tiradentes", (5, 1): "Dia do Trabalho", (6, 24): "São João (Recife)",
                 (7, 16): "N. Sra. do Carmo (Recife)", (9, 7): "Independência", (10, 12): "N. Sra. Aparecida",
                 (11, 2): "Finados", (11, 15): "Proclamação da República", (11, 20): "Consciência Negra",
                 (12, 8): "N. Sra. da Conceição (Recife)", (12, 25): "Natal"}
        for (m, d), n in fixos.items():
            lin.append((date(a, m, d), n))
        lin += [(p - timedelta(days=48), "Carnaval (segunda)"), (p - timedelta(days=47), "Carnaval (terça)"),
                (p - timedelta(days=2), "Sexta-Feira Santa"), (p + timedelta(days=60), "Corpus Christi")]
    return pd.DataFrame(lin, columns=["data", "nome"]).sort_values("data")


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    try:
        a301 = inmet_a301()
        a301.to_csv(DEST / "inmet_a301_horario.csv", index=False)
        print("INMET A301:", len(a301), "horas;", a301.inicio_hora.min(), "→", a301.inicio_hora.max(),
              "; chuva total", round(a301.chuva_mm.sum(), 1), "mm; metadados", a301.attrs.get("meta"))
    except Exception as e:
        print("INMET falhou:", repr(e))
    try:
        era = era5_openmeteo()
        era.to_csv(DEST / "era5_openmeteo_horario.csv", index=False)
        print("Open-Meteo (ECMWF IFS):", len(era), "horas; chuva total", round(era.chuva_era5_mm.sum(), 1), "mm")
    except Exception as e:
        print("Open-Meteo falhou:", repr(e))
    try:
        obs = uhslc_recife()
        coef = ajustar_mare(obs)
        anual = constantes_por_ano(obs)
        anual.to_csv(DEST / "mare_constantes_por_ano.csv", index=False)
        disp = anual.groupby("componente").agg(dp_amplitude_m=("amplitude_m", "std"), n_anos=("ano", "nunique"))
        # desvio circular da fase entre anos
        disp["dp_fase_graus"] = anual.groupby("componente").fase_graus.apply(
            lambda g: np.degrees(np.sqrt(-2 * np.log(np.abs(np.mean(np.exp(1j * np.radians(g))))))))
        tab = pd.DataFrame({"componente": coef.name, "amplitude_m": coef.A, "fase_graus": coef.g}).merge(
            disp, left_on="componente", right_index=True, how="left")
        tab.to_csv(DEST / "mare_constantes_recife_uhslc712.csv", index=False)
        prev = prever_mare(coef)
        prev.to_csv(DEST / "mare_prevista_recife_10min.csv", index=False)
        print("Maré: registro", obs.index.min(), "→", obs.index.max(), f"({len(obs)} h);",
              "M2 =", round(float(tab.set_index('componente').loc['M2', 'amplitude_m']), 3), "m;",
              "amplitude diária média prevista", round(prev.amplitude_dia_m.mean(), 2), "m")
    except Exception as e:
        print("Maré falhou:", repr(e))
    feriados().to_csv(DEST / "feriados_recife.csv", index=False)


if __name__ == "__main__":
    main()
