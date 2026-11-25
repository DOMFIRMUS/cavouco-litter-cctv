"""Experimento controlado de rastreamento e contagem em baixa taxa de quadros (Artigo 1).

Simula objetos levados pela deriva superficial e um detector imperfeito
(``cavouco.sintetico``) e mede, para cada rastreador, a precisão e a
revocação dos eventos de cruzamento da linha de contagem e o erro relativo de
contagem. Grades:

- A: intervalo entre quadros (1, 2, 3, 5, 10 s) × velocidade (10, 25, 50, 100 px/s);
- B: intervalo × revocação do detector (0,60; 0,75; 0,90);
- C: intervalo × taxa de chegada (1/60, 1/20, 1/8 por s);
- D: intervalo × falsos positivos por quadro (0; 0,3; 1; 2).

Rastreadores: deriva (proposto), Kalman sem priori de deriva, SORT por IoU,
vizinho mais próximo e ByteTrack (Ultralytics), cada um com e sem costura de
trilhas. Os tamanhos de caixa seguem a distribuição do conjunto anotado;
se existir ``saidas/velocidades_reais.json`` (gerado a partir das trilhas do
acervo), a velocidade de referência e a dispersão entre objetos vêm dele.

Saídas: ``saidas/tabelas/sintetico_resultados.csv`` (uma linha por corrida) e
``saidas/sintetico_resumo.json``.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, contagem, sintetico as si, util  # noqa: E402
from cavouco.rastreamento import RASTREADORES, costurar  # noqa: E402

SAIDAS = config.ARTIGO1 / "saidas"
RASTREADORES_AVAL = ["deriva", "kalman_sem_deriva", "iou_sort", "centroide", "bytetrack"]
SEMENTES = range(5)


def referencia() -> dict:
    ref = {"vel_media": 25.0, "vel_desvio": 6.0, "tam_mediana": 60.0, "tam_sigma_log": 0.45,
           "revocacao": 0.85, "fp_por_quadro": 0.3, "taxa_chegada": 1 / 30}
    arq = SAIDAS / "velocidades_reais.json"
    if arq.exists():
        ref.update({k: v for k, v in util.ler_json(arq).items() if k in ref})
    return ref


def corrida(args):
    grade, dt, vel, rev, taxa, fp, semente, ref = args
    util.baixar_prioridade()
    # direção da deriva fixa (diagonal do quadro, como no canal); só o módulo varia
    d = np.array([-0.9, 0.44]); d /= np.linalg.norm(d)
    c = si.Cenario(duracao_s=1800, taxa_chegada=taxa, vel_media=tuple(d * vel), vel_desvio=ref["vel_desvio"],
                   tam_mediana=ref["tam_mediana"], tam_sigma_log=ref["tam_sigma_log"], revocacao=rev,
                   fp_por_quadro=fp)
    ver = si.gerar(c, semente=semente)
    cen = np.array([960, 540]); p = np.array([-d[1], d[0]]) * 2000
    geom = {"agua": None, "linha": [(cen - p).tolist(), (cen + p).tolist()], "jusante": d.tolist()}
    ev = si.cruzamentos_verdadeiros(ver, geom["linha"], d, c.duracao_s)
    obs = si.observar(ver, c, dt, semente=semente + 1000)
    linhas = []
    for nome in RASTREADORES_AVAL:
        rt = RASTREADORES[nome](idade_max=max(6.0, 3 * dt))
        for t, a in obs:
            rt.atualizar(t, a[:, :6])
        frag = rt.finalizar(min_det=2)
        for cost in (False, True):
            trs = costurar(frag, gap_max=max(20.0, 6 * dt)) if cost else [x for x in frag if len(x["t"]) >= 3]
            m = si.avaliar_contagem(contagem.resumir(trs, geom), ev, janela_s=max(20.0, 4 * dt))
            linhas.append({"grade": grade, "dt": dt, "vel": vel, "revocacao_det": rev, "taxa_chegada": taxa,
                           "fp_por_quadro": fp, "semente": semente, "rastreador": nome, "costura": cost,
                           "n_trilhas": len(trs), **m})
    return linhas


def main():
    util.baixar_prioridade()
    ref = referencia()
    v0, r0, t0, f0 = ref["vel_media"], ref["revocacao"], ref["taxa_chegada"], ref["fp_por_quadro"]
    tarefas = []
    for dt, vel, s in product([1, 2, 3, 5, 10], [10, 25, 50, 100], SEMENTES):
        tarefas.append(("A", dt, vel, r0, t0, f0, s, ref))
    for dt, rev, s in product([1, 2, 3, 5], [0.6, 0.75, 0.9], SEMENTES):
        tarefas.append(("B", dt, v0, rev, t0, f0, s, ref))
    for dt, taxa, s in product([1, 2, 3, 5], [1 / 60, 1 / 20, 1 / 8], SEMENTES):
        tarefas.append(("C", dt, v0, r0, taxa, f0, s, ref))
    for dt, fp, s in product([1, 2, 3, 5], [0.0, 0.3, 1.0, 2.0], SEMENTES):
        tarefas.append(("D", dt, v0, r0, t0, fp, s, ref))
    with ProcessPoolExecutor(3) as ex:
        res = [x for lst in ex.map(corrida, tarefas, chunksize=4) for x in lst]
    df = pd.DataFrame(res)
    (SAIDAS / "tabelas").mkdir(parents=True, exist_ok=True)
    df.to_csv(SAIDAS / "tabelas" / "sintetico_resultados.csv", index=False)
    a = df[(df.grade == "A")].groupby(["rastreador", "costura", "dt", "vel"])[["precisao", "revocacao", "erro_contagem_rel"]].mean()
    util.salvar_json({"referencia": ref, "n_corridas": len(tarefas),
                      "grade_A": a.reset_index().to_dict(orient="records")}, SAIDAS / "sintetico_resumo.json")
    print(a.round(3).to_string())


if __name__ == "__main__":
    main()
