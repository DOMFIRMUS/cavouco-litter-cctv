"""Parâmetros reais para o experimento sintético de rastreamento (Artigo 1).

- Velocidade dos itens (referência do experimento): trilhas de lixo de TODO o acervo processado da vista 3
  (resumos por trilha em TRABALHO/trilhas, gerados por ``cavouco.series``), aceitas como na contagem (confiança média
  >= 0,35, >= 3 detecções, >= 60 % dos pontos sobre a água) e com duração >= 4 s; velocidade ao longo do sentido de
  jusante (Theil–Sen). Velocidade típica = mediana de |v| das trilhas em movimento (|v| > 2 px/s); percentil 90 de
  |v|; variação entre itens = mediana, nas janelas de 10 min com >= 3 trilhas, do desvio padrão das velocidades das
  trilhas da mesma janela (itens presentes ao mesmo tempo).
- Conferência independente do rastreador: velocidades das trajetórias de referência ligadas a partir das caixas
  humanas do conjunto anotado (``07b_validar_com_anotacoes.ligar_caixas``), por vista.
- Deriva do fluxo óptico da superfície (``quadros.parquet``, pares a cada 10 s, vista 3, acervo inteiro): só
  registrada. Até 24/11/2026 a referência vinha dela (rodada de 26/10/2026, com só 9–10/10/2024 processados: mediana
  de 18 px/s); no acervo inteiro ela dá 6–7 px/s, muito abaixo da velocidade dos itens, porque o fluxo óptico mede
  qualquer textura em movimento no quadro, inclusive em água quase parada (validação em
  ARTIGO_2/codigo/01b_validar_deriva.py).
- Tamanho das caixas: lado geométrico √(w·h) no quadro 1920x1080 das instâncias do conjunto anotado (todas as
  classes).

Saída: saidas/velocidades_reais.json (lido por 05_avaliar_rastreamento_sintetico.py).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, contagem, geometria, util  # noqa: E402

VISTA = 3
LIMIAR = 2.0     # px/s: abaixo disso a trilha está praticamente parada


def trilhas_vista(pasta: Path, vista: int) -> pd.DataFrame:
    cols = ["id", "vista", "t_ini", "t_fim", "dur_s", "n_det", "conf_med", "frac_agua", "vel_eixo"]
    partes = []
    for mes in sorted(util.tentar(os.listdir, pasta)):
        for nome in sorted(util.tentar(os.listdir, pasta / mes)):
            t = util.tentar(pd.read_parquet, pasta / mes / nome, columns=cols)
            partes.append(t[t.vista == vista])
    t = pd.concat(partes, ignore_index=True)
    t = t[(t.conf_med >= 0.35) & (t.n_det >= 3) & (t.frac_agua >= 0.6) & (t.dur_s >= 4) & np.isfinite(t.vel_eixo)]
    t = t.assign(instante=pd.to_datetime(t.id.str[:14], format="%Y%m%d%H%M%S")
                 + pd.to_timedelta((t.t_ini + t.t_fim) / 2, unit="s"))
    return t.assign(bin=t.instante.dt.floor("10min"))


def deriva_fluxo_optico(trabalho: Path, ids: set, eixo: np.ndarray) -> dict:
    partes = []
    n_vista, n_sem_fluxo, ilegiveis = 0, 0, []
    for pasta in util.listar_concluidos(trabalho / "proc"):        # glob perdia pastas em erro de E/S
        p = pasta / "quadros.parquet"
        if pasta.name not in ids:
            continue
        n_vista += 1
        if not util.existe(p):
            n_sem_fluxo += 1
            continue
        try:
            q = util.tentar(pd.read_parquet, p)
        except Exception:      # saída truncada (ver _comum/verificar_saidas.py): fica fora e é registrada
            ilegiveis.append(pasta.name)
            continue
        if "fluxo_dx" not in q or "k" not in q:
            n_sem_fluxo += 1
            continue
        q = q[q.dia & ~q.ir].dropna(subset=["fluxo_dx"])[["k", "fluxo_dx", "fluxo_dy"]]
        q["instante"] = pd.Timestamp(p.parent.name[:14]) + pd.to_timedelta(q.k, unit="s")
        partes.append(q)
    q = pd.concat(partes, ignore_index=True)
    q["v"] = (q.fluxo_dx * eixo[0] + q.fluxo_dy * eixo[1]) * (1920 / 480)
    m = q[q.v.abs() > LIMIAR].assign(a=lambda x: x.v.abs())
    mov = m.a
    w10 = m.groupby(m.instante.dt.floor("10min")).a.median()
    return {"of_vel_media": float(mov.median()), "of_vel_p90": float(np.percentile(mov, 90)),
            "of_desvio_medianas_10min": float(w10.std()), "of_n_pares": int(len(q)), "of_n_pares_movimento": int(len(mov)),
            "of_inicio": f"{q.instante.min():%Y-%m-%d}", "of_fim": f"{q.instante.max():%Y-%m-%d}",
            "of_n_gravacoes_vista3": n_vista, "of_n_gravacoes_usadas": len(partes), "of_n_sem_fluxo": n_sem_fluxo,
            "of_gravacoes_ilegiveis": ilegiveis}


def trajetorias_humanas(geo: dict) -> dict:
    """Velocidade das trajetórias de referência (caixas humanas ligadas), por vista com geometria."""
    caminho = Path(__file__).resolve().parent / "07b_validar_com_anotacoes.py"
    spec = importlib.util.spec_from_file_location("validar_anotacoes", caminho)
    m07 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m07)
    cx = m07.caixas_humanas()
    out = {}
    for v, gv in cx.groupby("vista"):
        if "jusante" not in geo.get(int(v), {}):
            continue
        jus = np.asarray(geo[int(v)]["jusante"], float); jus /= np.linalg.norm(jus)
        vel, dp = [], []
        for _, g in gv.groupby("id"):
            trs, _ = m07.ligar_caixas(g)
            vs = [contagem.velocidade_eixo(t["t"], t["cx"], t["cy"], jus) for t in trs
                  if len(t["t"]) >= 3 and t["t"][-1] - t["t"][0] >= 4]
            vel += vs
            if len(vs) >= 3:
                dp.append(float(np.std(vs, ddof=1)))
        vel = np.array(vel)
        if len(vel):
            out[str(int(v))] = {"n": int(len(vel)), "mediana": float(np.median(vel)),
                                "p90_abs": float(np.percentile(np.abs(vel), 90)),
                                "frac_montante": float((vel < -LIMIAR).mean()),
                                "desvio_no_video_mediana": float(np.median(dp)) if dp else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trabalho", default=str(config.TRABALHO))
    a = ap.parse_args()
    trabalho = Path(a.trabalho)
    geo = geometria.carregar()
    t = trilhas_vista(trabalho / "trilhas", VISTA)
    mov = t[t.vel_eixo.abs() > LIMIAR]
    sd = t.groupby("bin").vel_eixo.agg(["std", "size"])
    sd = sd[sd["size"] >= 3]["std"]
    meta = pd.read_csv(config.DADOS / "anotacoes" / "proshea_metadados.csv")
    lados = []
    for r in meta.itertuples():
        pth = Path(config.no_disco_atual(r.rotulo))      # caminhos gravados com a letra antiga do disco de dados
        if pth.exists():
            for ln in pth.read_text().split("\n"):
                c = ln.split()
                if len(c) >= 5:
                    lados.append(np.sqrt(float(c[3]) * 1920 * float(c[4]) * 1080))
    lados = np.array(lados)
    if not len(lados):
        raise SystemExit("nenhum rótulo do conjunto anotado encontrado (letra do disco de dados?)")
    vistas = pd.read_csv(config.DADOS / "vistas" / "vistas.csv")
    eixo = np.array(geo[VISTA]["eixo"], float); eixo /= np.linalg.norm(eixo)
    saida = {"vel_media": float(mov.vel_eixo.abs().median()), "vel_desvio": float(sd.median()),
             "vel_p90": float(np.percentile(mov.vel_eixo.abs(), 90)),
             "frac_acima_100": float((mov.vel_eixo.abs() > 100).mean()),
             "frac_montante": float((t.vel_eixo < -LIMIAR).mean()),
             "tam_mediana": float(np.median(lados)), "tam_sigma_log": float(np.std(np.log(lados))),
             "fonte_velocidade": f"trilhas de lixo aceitas da vista {VISTA}, {t.instante.min():%Y-%m-%d} a "
                                 f"{t.instante.max():%Y-%m-%d}, {len(t)} trilhas ({len(mov)} em movimento)",
             "fonte_tamanho": f"{len(lados)} caixas do conjunto anotado PROSHEA",
             "n_trilhas": int(len(t)), "n_trilhas_movimento": int(len(mov)), "n_janelas_desvio": int(len(sd)),
             "inicio": f"{t.instante.min():%Y-%m-%d}", "fim": f"{t.instante.max():%Y-%m-%d}",
             "n_dias": int(t.instante.dt.normalize().nunique()),
             "trajetorias_humanas": trajetorias_humanas(geo),
             **deriva_fluxo_optico(trabalho, set(vistas[vistas.vista == VISTA].id), eixo)}
    util.salvar_json(saida, config.ARTIGO1 / "saidas" / "velocidades_reais.json")
    print(saida)


if __name__ == "__main__":
    main()
