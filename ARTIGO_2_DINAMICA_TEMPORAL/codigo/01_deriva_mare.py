"""Deriva superficial medida pela câmera e maré (Artigo 2).

Para cada vista contável: deriva superficial (fluxo óptico de pares de quadros a cada 10 s,
mediana dos pontos móveis) projetada no eixo do canal, agregada em janelas de 10 min; sentido de
jusante confirmado pelo sinal da mediana; composto da deriva por fase da M2 (0 = preamar
prevista) e por classes da derivada da maré prevista; fração do tempo com deriva para montante.

Saídas: saidas/tabelas/deriva_10min.parquet, deriva_por_fase.csv, saidas/deriva_resumo.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, geometria, util  # noqa: E402

SAIDAS = config.ARTIGO2 / "saidas"
M2_H = 12.4206012


def main():
    util.baixar_prioridade()
    vistas = pd.read_csv(config.DADOS / "vistas" / "vistas.csv")
    vista_de = dict(zip(vistas.id, vistas.vista))
    geo = geometria.carregar()
    partes = []
    ilegiveis = []
    for pasta in util.listar_concluidos(config.TRABALHO / "proc"):     # glob perdia pastas em erro de E/S
        p = pasta / "quadros.parquet"
        v = vista_de.get(pasta.name)
        g = geo.get(int(v)) if v is not None and v == v else None
        if not g or not g.get("valida") or "eixo" not in g or not util.existe(p):
            continue
        try:
            q = util.tentar(pd.read_parquet, p, columns=None)
        except Exception:      # saída truncada (ver _comum/verificar_saidas.py): fica fora e é registrada
            ilegiveis.append(p.parent.name)
            continue
        if "fluxo_dx" not in q:
            continue
        q = q[q.dia & ~q.ir].dropna(subset=["fluxo_dx"])
        q = q[q.fluxo_n >= 5]
        if not len(q):
            continue
        e = np.array(g["eixo"], float); e /= np.linalg.norm(e)
        q = q.assign(instante=pd.Timestamp(p.parent.name[:14]) + pd.to_timedelta(q.k, unit="s"), vista=int(v),
                     v_eixo=(q.fluxo_dx * e[0] + q.fluxo_dy * e[1]) * (1920 / 480))
        partes.append(q[["instante", "vista", "v_eixo", "fluxo_n", "energia"]])
    d = pd.concat(partes)
    d10 = d.set_index("instante").groupby("vista").resample("10min").v_eixo.median().dropna().reset_index()
    mare = pd.read_csv(config.DADOS / "externos" / "mare_prevista_recife_10min.csv", parse_dates=["instante"])
    d10 = d10.merge(mare, on="instante", how="left")
    resumo = {}
    linhas = []
    for v, g in d10.groupby("vista"):
        sinal = float(np.sign(g.v_eixo.median()))       # +1 se a deriva típica segue +eixo
        jus = g.v_eixo * sinal                            # positivo = para jusante
        g = g.assign(v_jus=jus, fase=(g.h_desde_preamar / M2_H * 12.42).clip(0, 12.42))
        bins = np.arange(0, 12.5, 1.0)
        comp = g.groupby(pd.cut(g.fase, bins)).v_jus.agg(["median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75), "size"])
        comp.columns = ["mediana", "q25", "q75", "n"]
        for iv, r in comp.iterrows():
            linhas.append({"vista": v, "horas_apos_preamar": iv.mid, **r.to_dict()})
        r_dh = float(np.corrcoef(g.v_jus, g.mare_dhdt_m_h)[0, 1]) if g.mare_dhdt_m_h.notna().sum() > 30 else np.nan
        resumo[int(v)] = {"jusante_sinal_eixo": sinal, "n_janelas": int(len(g)), "mediana_px_s": float(g.v_jus.median()),
                          "frac_montante": float((g.v_jus < -2).mean()), "frac_parado": float((g.v_jus.abs() <= 2).mean()),
                          "r_deriva_dhdt": r_dh,
                          "jusante_atual_yaml": geo[int(v)].get("jusante"), "confirmado_yaml": geo[int(v)].get("jusante_confirmado")}
    (SAIDAS / "tabelas").mkdir(parents=True, exist_ok=True)
    d10.to_parquet(SAIDAS / "tabelas" / "deriva_10min.parquet", index=False)
    pd.DataFrame(linhas).to_csv(SAIDAS / "tabelas" / "deriva_por_fase.csv", index=False)
    util.salvar_json({**{str(k): r for k, r in resumo.items()}, "_gravacoes_ilegiveis": ilegiveis},
                     SAIDAS / "deriva_resumo.json")
    for v, r in resumo.items():
        print(v, r)
    if ilegiveis:
        print(f"{len(ilegiveis)} gravações com quadros.parquet ilegível ficaram fora: {ilegiveis[:5]}")


if __name__ == "__main__":
    main()
