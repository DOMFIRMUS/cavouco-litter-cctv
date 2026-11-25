"""Ajuste dos parâmetros do rastreador Kalman nas trajetórias humanas dos vídeos de TREINO do PROSHEA (Artigo 1).

Grade de ruído de aceleração (sigma_acel), incerteza inicial da velocidade (sigma_v0) e teto do desvio em
relação à posição prevista (desvio_max_rel, em lados de caixa), com as caixas humanas subamostradas a 1, 2, 3 e 5 s (mesma rotina de
07b_validar_com_anotacoes.py). A escolha maximiza o F1 médio a 1–3 s; os vídeos de teste e validação ficam de
fora e servem à avaliação em 07b. A primeira linha (1 px/s², 12 px/s) é a calibração anterior, feita no
experimento sintético.

Saída: saidas/tabelas/ajuste_rastreador_trajetorias_treino.csv
"""
from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1] / "_comum"))
from cavouco import config, contagem, geometria, trilhas, util  # noqa: E402

_e = importlib.util.spec_from_file_location("v07b", AQUI / "07b_validar_com_anotacoes.py")
v = importlib.util.module_from_spec(_e); _e.loader.exec_module(v)


def main():
    util.baixar_prioridade()
    cx = v.caixas_humanas()
    geo = geometria.carregar()
    dados = []
    for vid, g in cx[cx.divisao == "train"].groupby("id"):
        vista = int(g.vista.iat[0])
        if not geo.get(vista, {}).get("valida") or not geo.get(vista, {}).get("linha"):
            continue
        geom = geometria.da_vista(vista); bl = v.blocos(g.k.to_numpy())
        refs, _ = v.ligar_caixas(g)
        rr = contagem.resumir(refs, geom); ref = rr[rr.cruzamento != 0]
        det = g[g.cls >= 0].assign(conf=0.9)[["k", "x1", "y1", "x2", "y2", "conf", "cls"]]
        dados.append((geom, bl, ref, det))

    def avaliar(p, **params):
        na = nr = vp = 0
        for geom, bl, ref, det in dados:
            ks = np.concatenate([np.arange(a - a % p + (p if a % p else 0), b + 1, p) for a, b in bl])
            trs = trilhas.rastrear(det, ks, "deriva", passo=p, costura=True, **params)
            au = contagem.filtrar_contaveis(contagem.resumir(trs, geom)) if trs else pd.DataFrame()
            na += len(au); nr += len(ref); vp += v.casar(au, ref, 10.0 + p)
        return vp / nr, (vp / na if na else np.nan)

    # (sigma_acel, sigma_med_rel, sigma_v0, desvio_max_rel): a 1a linha é a calibração sintética anterior; o teto do
    # desvio em relação à posição prevista (lados de caixa) evita que uma trilha sem detecção capture o item seguinte
    grade = [(1.0, 0.15, 12.0, None)] + list(itertools.product((1.0, 6.0, 10.0), (0.15,), (12.0, 25.0),
                                                                (None, 1.5, 2.5, 4.0)))[1:]
    linhas = []
    for sa, smr, sv0, dm in grade:
        r = {"sigma_acel": sa, "sigma_med_rel": smr, "sigma_v0": sv0, "desvio_max_rel": dm}
        for p in (1, 2, 3, 5):
            r[f"rev{p}"], r[f"prec{p}"] = avaliar(p, sigma_acel=sa, sigma_med_rel=smr, sigma_v0=sv0, desvio_max_rel=dm)
        linhas.append(r)
    d = pd.DataFrame(linhas)
    d["f1_medio_1a3s"] = np.mean([2 * d[f"rev{p}"] * d[f"prec{p}"] / (d[f"rev{p}"] + d[f"prec{p}"]) for p in (1, 2, 3)], 0)
    d["escolhido"] = d.f1_medio_1a3s == d.f1_medio_1a3s.max()
    d["n_cruzamentos_ref"] = sum(len(x[2]) for x in dados)
    d.to_csv(config.ARTIGO1 / "saidas" / "tabelas" / "ajuste_rastreador_trajetorias_treino.csv", index=False)
    print(d.sort_values("f1_medio_1a3s", ascending=False).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
