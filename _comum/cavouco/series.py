"""Séries temporais de contagem e covariáveis de imagem (Artigo 2).

Para cada gravação processada: roda o rastreamento e a contagem
(``trilhas.processar_gravacao``) com a geometria da sua vista, guarda o resumo
por trilha e agrega em janelas de ``janela`` minutos:

- contagens de cruzamentos por classe e sentido (jusante/montante);
- esforço: quadros válidos enviados ao detector (dia, sem IR) e minutos
  equivalentes;
- covariáveis de imagem: brilho, saturação, nitidez, fração saturada
  (reflexo), energia de diferença (chuva/ondulação) e deriva superficial
  projetada no eixo do canal (px/s, positiva para jusante).

Uso:  python -m cavouco.series [--janela 10] [--rastreador deriva]
Saídas: TRABALHO/trilhas/<AAAAMM>/<id>.parquet e DADOS/series/serie_<janela>min.parquet
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, geometria, util
from .processar import pasta_saida
from .trilhas import ESCALA_FLUXO, processar_gravacao

CLASSES = {0: "naoplast", 1: "plast", 2: "indet"}


def _vistas() -> dict:
    arq = config.DADOS / "vistas" / "vistas.csv"
    if not arq.exists():
        return {}
    v = pd.read_csv(arq)
    return dict(zip(v.id.astype(str), v.vista))


def agregar_gravacao(args) -> pd.DataFrame | dict | None:
    """Janelas de uma gravação; None se não há o que agregar; {"id", "erro"} se a gravação falhou."""
    id_ = args[0]
    try:
        return util.tentar(_agregar, *args)        # repete em erro momentâneo de E/S do disco USB
    except Exception as e:  # uma gravação problemática não derruba a série inteira
        return {"id": id_, "erro": repr(e)[:300]}


def _agregar(id_, vista, janela, rastreador, params) -> pd.DataFrame | None:
    util.baixar_prioridade()
    pasta = pasta_saida(id_)
    meta = util.ler_json(pasta / "ok.json")
    if meta.get("sem_quadros") or not util.existe(pasta / "det.parquet"):
        return None
    inicio = pd.to_datetime(id_[:14], format="%Y%m%d%H%M%S")
    quadros = pd.read_parquet(pasta / "quadros.parquet")
    if quadros.empty or "k" not in quadros:       # gravações de 1–2 s do NVR: nenhum quadro decodificado
        return None
    passo = int(meta.get("passo_dia", 2))
    geom = geometria.da_vista(vista)
    jus = np.asarray(geom["jusante"], float); jus /= np.linalg.norm(jus)
    q = quadros.copy()
    q["instante"] = inicio + pd.to_timedelta(q.k, unit="s")
    q["bin"] = q.instante.dt.floor(f"{janela}min")
    q["valido"] = q.dia & ~q.ir & (q.k % passo == 0)
    if "fluxo_dx" in q:
        q["fluxo_eixo"] = (q.fluxo_dx * jus[0] + q.fluxo_dy * jus[1]) * ESCALA_FLUXO
    else:
        q["fluxo_eixo"] = np.nan
    agg = q.groupby("bin").agg(
        quadros_validos=("valido", "sum"), brilho=("brilho", "mean"), saturacao=("saturacao", "mean"),
        nitidez=("nitidez", "median"), frac_saturada=("frac_saturada", "mean"),
        frac_ir=("ir", "mean"), energia=("energia", "mean") if "energia" in q else ("brilho", "size"),
        fluxo_eixo=("fluxo_eixo", "median"), fluxo_n=("fluxo_n", "median") if "fluxo_n" in q else ("brilho", "size"))
    agg["esforco_min"] = agg.quadros_validos * passo / 60.0
    # trilhas e contagens
    trs = processar_gravacao(id_, vista, rastreador=rastreador, passo_dia=passo, **params)
    dest = config.TRABALHO / "trilhas" / id_[:6]
    dest.mkdir(parents=True, exist_ok=True)
    trs.to_parquet(dest / f"{id_}.parquet", index=False) if len(trs) else None
    for c, nome in CLASSES.items():
        for s, sent in ((1, "jus"), (-1, "mon")):
            agg[f"n_{nome}_{sent}"] = 0
    if len(trs):
        from .contagem import filtrar_contaveis
        ok = filtrar_contaveis(trs)
        if len(ok):
            ok = ok.assign(bin=pd.to_datetime(ok.instante_cruz).dt.floor(f"{janela}min"))
            for (b, c, s), n in ok.groupby(["bin", "classe", "cruzamento"]).size().items():
                col = f"n_{CLASSES[int(c)]}_{'jus' if s > 0 else 'mon'}"
                if b in agg.index:
                    agg.loc[b, col] += n
    agg["n_total_jus"] = agg[[f"n_{n}_jus" for n in CLASSES.values()]].sum(1)
    agg["n_total_mon"] = agg[[f"n_{n}_mon" for n in CLASSES.values()]].sum(1)
    agg.insert(0, "id", id_)
    agg.insert(1, "vista", vista)
    return agg.reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--janela", type=int, default=10)
    ap.add_argument("--rastreador", default="deriva")
    ap.add_argument("--processos", type=int, default=3)
    ap.add_argument("--amostra", type=int, default=None,
                    help="teste: só N gravações sorteadas entre as que já têm detecções")
    a = ap.parse_args(argv)
    util.baixar_prioridade()
    vistas = _vistas()
    validas = {v for v, g in geometria.carregar().items() if g.get("valida", True) and g.get("linha")}
    feitos = [p.name for p in util.listar_concluidos(config.TRABALHO / "proc")]
    if a.amostra:
        com_det = [i for i in feitos if (pasta_saida(i) / "det.parquet").exists() and vistas.get(i) in validas]
        feitos = sorted(np.random.default_rng(config.SEMENTE).choice(com_det, min(a.amostra, len(com_det)),
                                                                      replace=False))
    # só as vistas de contagem: as demais (barreira, preset ocasional, vista não identificada) ficam fora
    fora = [i for i in feitos if vistas.get(i) not in validas]
    tarefas = [(i, vistas.get(i), a.janela, a.rastreador, {}) for i in feitos if vistas.get(i) in validas]
    with ProcessPoolExecutor(a.processos) as ex:
        res = list(ex.map(agregar_gravacao, tarefas, chunksize=8))
    erros = [r for r in res if isinstance(r, dict)]
    partes = [r for r in res if isinstance(r, pd.DataFrame)]
    if erros:
        pd.DataFrame(erros).to_csv(config.TRABALHO / "series_erros.csv", index=False)
    print(f"{len(feitos)} gravações processadas; {len(fora)} fora das vistas de contagem; {len(partes)} agregadas; "
          f"{len(erros)} com erro" + (" (series_erros.csv)" if erros else ""), flush=True)
    serie = pd.concat(partes, ignore_index=True)
    # janelas partilhadas por duas gravações (bordas de arquivo): soma esforço e contagens
    soma = [c for c in serie.columns if c.startswith("n_") or c in ("quadros_validos", "esforco_min")]
    media = [c for c in serie.columns if c not in soma + ["bin", "id", "vista"]]
    g = serie.groupby("bin")
    out = g[soma].sum().join(g[media].mean()).join(g.vista.agg(lambda v: v.mode().iat[0] if v.notna().any() else np.nan))
    destino = config.DADOS / "series"
    destino.mkdir(parents=True, exist_ok=True)
    out.reset_index().to_parquet(destino / f"serie_{a.janela}min.parquet", index=False)
    util.salvar_json({"gravacoes": len(feitos), "agregadas": len(partes), "erros": len(erros),
                      "amostra_de_teste": bool(a.amostra), "rastreador": a.rastreador},
                     destino / f"serie_{a.janela}min_info.json")
    print(f"{len(feitos)} gravações; {len(out)} janelas de {a.janela} min; "
          f"esforço {out.esforco_min.sum() / 60:.0f} h; cruzamentos {int(out.n_total_jus.sum())} jus / "
          f"{int(out.n_total_mon.sum())} mon")


if __name__ == "__main__":
    main()
