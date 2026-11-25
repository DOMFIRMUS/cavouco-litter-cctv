"""Chuva: série do ECMWF IFS pelo Open-Meteo (colunas era5; não é a reanálise ERA5, ver externos.era5_openmeteo)
contra a estação automática do INMET (A301, só 2026) e índice de chuva da câmera (Artigo 2).

1. IFS x INMET, horário, nas horas com os dois: correlação de Pearson (log1p) e de Spearman, total e viés, a
   concordância na detecção de horas chuvosas (>= 0,2 mm/h): sensibilidade e especificidade do IFS, e a defasagem
   (−6 a +6 h) de máxima correlação cruzada (positiva = o IFS atrasa em relação à estação), que ajuda a ler o tempo
   de resposta dos cruzamentos estimado com a chuva do IFS.
2. Índice de chuva da câmera: energia de diferença entre os quadros de cada par (anéis de gotas na superfície),
   média por hora e padronizada por vista (o zoom muda a escala), contra a chuva do INMET na mesma hora:
   correlação de Spearman e área sob a curva ROC para separar horas com e sem chuva (>= 0,2 mm/h).
Só horas diurnas observadas entram (o índice vem das janelas de 10 min da série).

Saídas: saidas/chuva_camera.json e saidas/tabelas/chuva_camera_horas.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, estatistica as est, util  # noqa: E402

SAIDAS = config.ARTIGO2 / "saidas"
EXT = config.DADOS / "externos"
LIMIAR = 0.2      # mm/h


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Área sob a curva ROC pela estatística U de Mann–Whitney (0,5 = acaso)."""
    if not len(pos) or not len(neg):
        return np.nan
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


def main():
    era = pd.read_csv(EXT / "era5_openmeteo_horario.csv", parse_dates=["inicio_hora"]).set_index("inicio_hora")
    inm = pd.read_csv(EXT / "inmet_a301_horario.csv", parse_dates=["inicio_hora"]).set_index("inicio_hora")
    h = era[["chuva_era5_mm"]].join(inm[["chuva_mm"]], how="inner").dropna()
    res = {"n_horas_era5_inmet": int(len(h)), "periodo_inmet": [str(h.index.min()), str(h.index.max())]}
    if len(h) > 24:
        a, b = h.chuva_era5_mm.to_numpy(), h.chuva_mm.to_numpy()
        res.update({"r_pearson_log1p": float(np.corrcoef(np.log1p(a), np.log1p(b))[0, 1]),
                    "rho_spearman": float(stats.spearmanr(a, b).statistic),
                    "total_era5_mm": float(a.sum()), "total_inmet_mm": float(b.sum()),
                    "sensibilidade_era5": float(((a >= LIMIAR) & (b >= LIMIAR)).sum() / max(1, (b >= LIMIAR).sum())),
                    "especificidade_era5": float(((a < LIMIAR) & (b < LIMIAR)).sum() / max(1, (b < LIMIAR).sum()))})
        # série horária regular (as horas sem estação ficam vazias) para que o deslocamento seja em horas
        hh = h.reindex(pd.date_range(h.index.min(), h.index.max(), freq="h"))
        cc = est.correlacao_cruzada(np.log1p(hh.chuva_mm), np.log1p(hh.chuva_era5_mm), range(-6, 7))
        k = cc.loc[cc.r.idxmax()]
        res.update({"defasagem_era5_h": int(k.defasagem), "r_defasagem_era5": float(k.r),
                    "r_defasagem_0": float(cc.loc[cc.defasagem == 0, "r"].iat[0]),
                    "correlacao_cruzada": cc.to_dict(orient="records")})
    s = pd.read_parquet(config.DADOS / "series" / "serie_10min_analise.parquet")
    s = s[(s.esforco_min > 0) & s.energia.notna()].copy()
    s["hora_cheia"] = pd.to_datetime(s.bin).dt.floor("h")
    e = s.groupby(["hora_cheia", "vista"]).energia.mean().reset_index()
    e["energia_z"] = e.groupby("vista").energia.transform(lambda x: (x - x.mean()) / x.std())
    e = e.merge(inm[["chuva_mm"]], left_on="hora_cheia", right_index=True, how="inner").dropna()
    e.to_csv(SAIDAS / "tabelas" / "chuva_camera_horas.csv", index=False)
    res["n_horas_camera_inmet"] = int(len(e))
    if len(e) > 24:
        chove = e.chuva_mm >= LIMIAR
        res.update({"rho_camera_inmet": float(stats.spearmanr(e.energia_z, e.chuva_mm).statistic),
                    "auc_camera": auc(e.energia_z[chove].to_numpy(), e.energia_z[~chove].to_numpy()),
                    "n_horas_chuvosas": int(chove.sum())})
        res["por_vista"] = {int(v): {"n": int(len(g)), "auc": auc(g.energia_z[g.chuva_mm >= LIMIAR].to_numpy(),
                                                                    g.energia_z[g.chuva_mm < LIMIAR].to_numpy())}
                            for v, g in e.groupby("vista")}
    util.salvar_json(res, SAIDAS / "chuva_camera.json")
    print(res)


if __name__ == "__main__":
    main()
