"""Desempenho do processamento do acervo (Artigo 1), a partir dos tempos gravados em cada ok.json.

Para as gravações diurnas processadas no modo de cache (decodificação + estatísticas + fluxo óptico, um quadro a
cada 2 s guardado em JPEG) e depois detectadas na iGPU sobre o cache, resume: quadros decodificados por segundo de
CPU, tempo de detecção por quadro na iGPU (OpenVINO, lote 4, entrada 384x640) e o tempo por hora de vídeo, com
a CPU dividida com outros trabalhos, como no uso real.

Saída: saidas/desempenho.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, util  # noqa: E402


def main():
    linhas = []
    for pasta in util.listar_concluidos(config.TRABALHO / "proc"):
        try:
            m = util.tentar(util.ler_json, pasta / "ok.json")
        except Exception:
            continue
        if m.get("sem_quadros") or not m.get("cache") or "tempo_det_cache_s" not in m:
            continue
        t = m.get("tempo_s", {})
        linhas.append({"id": m["id"], "dur_s": m.get("dur_s"), "n_decod": m.get("n_decodificados"),
                       "n_cache": m.get("n_cache"), "t_decod": t.get("decod"), "t_fluxo": t.get("fluxo"),
                       "t_total": t.get("total"), "t_det": m.get("tempo_det_cache_s"),
                       "fim": m.get("concluido_em")})
    d = pd.DataFrame(linhas).dropna(subset=["t_total", "t_det", "n_cache"])
    d = d[(d.n_cache > 100) & (d.dur_s > 1500)]
    horas = d.dur_s / 3600
    r = {"n_gravacoes": int(len(d)),
         "decod_quadros_por_s": float((d.n_decod / d.t_decod).median()),
         "ms_por_quadro_decod": float((1000 * d.t_decod / d.n_decod).median()),
         "ms_por_quadro_det_igpu": float((1000 * d.t_det / d.n_cache).median()),
         "min_cache_por_hora_video": float((d.t_total / 60 / horas).median()),
         "min_det_por_hora_video": float((d.t_det / 60 / horas).median()),
         "frac_tempo_fluxo": float((d.t_fluxo / d.t_total).median()),
         "quadros_cache_por_hora": float((d.n_cache / horas).median())}
    util.salvar_json(r, config.ARTIGO1 / "saidas" / "desempenho.json")
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    main()
