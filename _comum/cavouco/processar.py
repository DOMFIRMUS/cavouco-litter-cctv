"""Processamento em lote, retomável, do acervo de vídeo.

Para cada gravação de 30 min grava em ``TRABALHO/proc/<AAAAMM>/<id>/``:

- ``det.parquet``      detecções brutas (conf >= 0,10) dos quadros diurnos processados
- ``quadros.parquet``  estatísticas por quadro decodificado (brilho, saturação, nitidez,
                       reflexo, modo IR, deriva superficial global, energia de diferença)
- ``grades.npz``       fluxo (6x8: dx, dy, n) e energia (6x8) por par de quadros
- ``miniaturas.npz``   miniaturas JPEG 480x270 a cada 60 s e o recorte da legenda (OSD)
- ``ok.json``          metadados e tempos; sua presença marca o arquivo como concluído

De dia (nascer + 20 min a pôr − 20 min) decodifica um quadro a cada ``passo_dia``
segundos e roda o detector; à noite decodifica pares de quadros consecutivos a
cada ``passo_noite`` segundos, só para fluxo, energia e estatísticas (a câmera
está em modo infravermelho e o detector não foi treinado para isso).

O rastreamento e a contagem são feitos depois sobre as detecções salvas
(``cavouco.trilhas``), o que permite comparar rastreadores sem reprocessar o vídeo.

Uso:
    python -m cavouco.processar --modelo <pasta_openvino> [--processos 3] [--limite 50]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
import traceback
from datetime import datetime, timedelta
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config, hidro_imagem as hi, sol, util, video

_DET = None
_CFG = None


def pasta_saida(id_: str) -> Path:
    return config.TRABALHO / "proc" / id_[:6] / id_


def _iniciar(modelo, dispositivo, cfg):
    global _DET, _CFG
    util.baixar_prioridade(cfg.get("prioridade", "abaixo"))
    cv2.setNumThreads(1)
    from .deteccao import DetectorOV
    _DET = DetectorOV(modelo, dispositivo=dispositivo, conf_min=cfg["conf_min"]) if modelo else None
    _CFG = cfg


def _plano(inicio: datetime, n: int, passo_dia: int, passo_fluxo: int, passo_noite: int | None):
    """Índices a decodificar, quais vão ao detector e quais são diurnos.

    De dia: um quadro a cada ``passo_dia`` s para o detector, mais pares
    (k, k+1) a cada ``passo_fluxo`` s para o fluxo; à noite, se ``passo_noite``
    for dado, só os pares a cada ``passo_noite`` s. A noite é opcional: ler um
    arquivo inteiro do disco para decodificar 4–7 % dos quadros custa caro, e
    o ciclo semidiurno da maré já aparece inteiro no período diurno.
    """
    na, po = sol.nascer_por(inicio.date())
    m = timedelta(minutes=20)
    k = np.arange(n)
    dia = np.array([(na + m) <= inicio + timedelta(seconds=int(i)) <= (po - m) for i in k])
    detectar = dia & (k % passo_dia == 0)
    par = dia & (k % passo_fluxo <= 1)
    if passo_noite:
        par |= ~dia & (k % passo_noite <= 1)
    return detectar | par, detectar, dia


def processar_arquivo(tarefa: dict) -> dict:
    cfg = _CFG
    t_total = time.time()
    saida = pasta_saida(tarefa["id"])
    saida.mkdir(parents=True, exist_ok=True)
    inicio = datetime.fromisoformat(tarefa["inicio"])
    n_max = int(round(tarefa["dur_s"])) + 5
    quer, detectar, dia = _plano(inicio, n_max, cfg["passo_dia"], cfg["passo_fluxo"], cfg["passo_noite"])
    corte = tarefa.get("sobrepoe_ate")
    k_min = 0
    if isinstance(corte, str) and corte:
        k_min = max(0, int((datetime.fromisoformat(corte) - inicio).total_seconds()))
    if not quer[k_min:].any():           # arquivo todo à noite (sem passada noturna): nem abre
        meta = {**tarefa, "sem_quadros": True, "n_decodificados": 0, "n_detectados": 0, "n_deteccoes": 0,
                "passo_noite": cfg["passo_noite"], "concluido_em": datetime.now().isoformat(timespec="seconds")}
        util.salvar_json(meta, saida / "ok.json")
        return meta
    # o vídeo é decodificado já na resolução de entrada do detector (sem o preenchimento) ou,
    # no modo cache, na resolução do cache de quadros
    if _DET is not None:
        tam = _DET.tamanho_conteudo(config.LARGURA, config.ALTURA)
    elif cfg.get("cache"):
        tam = (cfg["largura_cache"], int(round(cfg["largura_cache"] * config.ALTURA / config.LARGURA)))
    else:
        tam = hi.REDUZIDA
    escala = config.LARGURA / tam[0]
    cache_fh = open(saida / "cache_quadros.bin.tmp", "wb") if cfg.get("cache") else None
    cache_idx = []

    dets, linhas, grades_f, grades_e, ks_par = [], [], [], [], []
    miniaturas = {}
    lote_img, lote_k = [], []
    tempo = {"decod": 0.0, "det": 0.0, "fluxo": 0.0}
    g_ant, k_ant, ir_ant = None, None, None

    def rodar_lote():
        if not lote_img:
            return
        t = time.time()
        res = _DET.detectar(lote_img, escala_saida=escala)
        tempo["det"] += time.time() - t
        for k, r in zip(lote_k, res):
            for x1, y1, x2, y2, c, cl in r:
                dets.append((k, x1, y1, x2, y2, c, int(cl)))
        lote_img.clear(); lote_k.clear()

    t_dec = time.time()
    n_dec = 0
    for q in video.iterar_indices(tarefa["caminho"], inicio, lambda k: k_min <= k < n_max and quer[k], tamanho=tam):
        tempo["decod"] += time.time() - t_dec
        k = q.indice
        n_dec += 1
        t = time.time()
        # estatísticas de imagem (brilho, saturação, nitidez, IR) mudam devagar: calculadas a cada
        # 10 s e nos pares de fluxo; nos demais quadros repete-se o último estado de IR
        # par de fluxo = (k-1, k) com k na posição 1 do ciclo de pares (só um par por ciclo)
        ciclo = cfg["passo_fluxo"] if dia[k] else (cfg["passo_noite"] or cfg["passo_fluxo"])
        par = g_ant is not None and k - k_ant == 1 and k % ciclo == 1
        calc = (k % 10 == 0) or par or ir_ant is None
        red = q.imagem if tam == hi.REDUZIDA else hi.reduzir(q.imagem)
        g = cv2.cvtColor(red, cv2.COLOR_BGR2GRAY) if (calc or k % 60 == 0) else None
        if calc:
            st = hi.estatisticas(red)
            ir = hi.modo_ir(st)
            ir_ant = ir
            linha = {"k": k, "dia": bool(dia[k]), "ir": ir, **st}
        else:
            ir = ir_ant
            linha = {"k": k, "dia": bool(dia[k]), "ir": ir}
        if par:
            gr, res = hi.fluxo_grade(g_ant, g)
            linha.update(res)
            grades_f.append(gr.astype(np.float16))
            grades_e.append(hi.energia_grade(g_ant, g).astype(np.float16))
            ks_par.append(k)
            linha["energia"] = float(grades_e[-1].mean())
        tempo["fluxo"] += time.time() - t
        linhas.append(linha)
        if k % 60 == 0 or n_dec == 1:
            ok, buf = cv2.imencode(".jpg", red, [cv2.IMWRITE_JPEG_QUALITY, 85])
            miniaturas[f"k{k:04d}"] = np.frombuffer(buf.tobytes(), np.uint8)
        if detectar[k] and not ir and _DET is not None:
            lote_img.append(q.imagem); lote_k.append(k)
            if len(lote_img) >= cfg["lote"]:
                rodar_lote()
        elif detectar[k] and not ir and cache_fh is not None:
            ok, buf = cv2.imencode(".jpg", q.imagem, [cv2.IMWRITE_JPEG_QUALITY, cfg.get("qualidade_cache", 85)])
            cache_idx.append((k, cache_fh.tell(), len(buf)))
            cache_fh.write(buf.tobytes())
        g_ant, k_ant = g, k
        t_dec = time.time()
    rodar_lote()
    if cache_fh is not None:
        cache_fh.close()
        np.save(saida / "cache_idx.npy", np.array(cache_idx, np.int64).reshape(-1, 3))
        os.replace(saida / "cache_quadros.bin.tmp", saida / "cache_quadros.bin")
    # recorte da legenda de data e hora em resolução plena (um quadro por arquivo)
    if linhas:
        q0 = video.quadro_em(tarefa["caminho"], inicio, linhas[0]["k"])
        if q0 is not None:
            ok, buf = cv2.imencode(".png", cv2.cvtColor(q0.imagem[1005:1065, 1480:1910], cv2.COLOR_BGR2GRAY))
            miniaturas["osd"] = np.frombuffer(buf.tobytes(), np.uint8)
            miniaturas["osd_k"] = np.array([linhas[0]["k"]])

    if _DET is not None:
        salvar_deteccoes(dets, saida)
    pd.DataFrame(linhas).to_parquet(saida / "quadros.parquet", index=False)
    np.savez_compressed(saida / "grades.npz", k=np.array(ks_par, np.int32),
                        fluxo=np.array(grades_f).reshape(-1, *hi.GRADE, 3),
                        energia=np.array(grades_e).reshape(-1, *hi.GRADE))
    np.savez(saida / "miniaturas.npz", **miniaturas)
    meta = {**tarefa, "n_decodificados": n_dec, "n_detectados": int(detectar[k_min:].sum()),
            "n_deteccoes": len(dets), "k_min": k_min, "tamanho_decod": list(tam),
            "passo_dia": cfg["passo_dia"], "passo_fluxo": cfg["passo_fluxo"], "passo_noite": cfg["passo_noite"],
            "modelo": cfg["modelo"], "cache": bool(cache_fh is not None), "n_cache": len(cache_idx),
            "tempo_s": {**{k: round(v, 2) for k, v in tempo.items()}, "total": round(time.time() - t_total, 2)},
            "concluido_em": datetime.now().isoformat(timespec="seconds")}
    util.salvar_json(meta, saida / "ok.json")
    return meta


def salvar_deteccoes(dets, saida: Path, nome: str = "det.parquet"):
    pd.DataFrame(dets, columns=["k", "x1", "y1", "x2", "y2", "conf", "cls"]).astype(
        {"k": "int32", "x1": "float32", "y1": "float32", "x2": "float32", "y2": "float32", "conf": "float32", "cls": "int8"}
    ).to_parquet(saida / nome, index=False)


def ler_cache(saida: Path):
    """Itera (k, imagem BGR) sobre o cache de quadros de uma gravação."""
    idx = np.load(saida / "cache_idx.npy")
    with open(saida / "cache_quadros.bin", "rb") as fh:
        for k, off, n in idx:
            fh.seek(off)
            yield int(k), cv2.imdecode(np.frombuffer(fh.read(n), np.uint8), cv2.IMREAD_COLOR)


def detectar_cache(id_: str) -> dict:
    """Roda o detector (worker já iniciado) sobre o cache de uma gravação e grava det.parquet."""
    saida = pasta_saida(id_)
    meta = util.ler_json(saida / "ok.json")
    t0 = time.time()
    dets, lote_img, lote_k = [], [], []

    def rodar():
        if not lote_img:
            return
        for k, r in zip(lote_k, _DET.detectar(lote_img, escala_saida=config.LARGURA / lote_img[0].shape[1])):
            for x1, y1, x2, y2, c, cl in r:
                dets.append((k, x1, y1, x2, y2, c, int(cl)))
        lote_img.clear(); lote_k.clear()
    for k, img in ler_cache(saida):
        lote_img.append(img); lote_k.append(k)
        if len(lote_img) >= _CFG["lote"]:
            rodar()
    rodar()
    salvar_deteccoes(dets, saida)
    meta.update({"modelo": _CFG["modelo"], "n_deteccoes": len(dets), "detectado_em": datetime.now().isoformat(timespec="seconds"),
                 "tempo_det_cache_s": round(time.time() - t0, 2)})
    util.salvar_json(meta, saida / "ok.json")
    util.salvar_json({"modelo": _CFG["modelo"]}, saida / "det_ok.json")
    return meta


def _registrar_erro(erro: dict, nome: str):
    """Grava o erro na pasta da gravação; se a própria pasta estiver ilegível (ex.: entrada de diretório
    corrompida no exFAT), anota no registro central e segue."""
    try:
        util.salvar_json(erro, pasta_saida(erro["id"]) / nome)
    except OSError:
        with open(config.TRABALHO / "erros_pastas.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({k: erro[k] for k in ("id", "erro")}, ensure_ascii=False) + "\n")


def _seguro_det(id_):
    try:
        return detectar_cache(id_)
    except Exception as e:
        erro = {"id": id_, "erro": repr(e), "trace": traceback.format_exc()[-2000:]}
        _registrar_erro(erro, "erro_det.json")
        return erro


def _seguro(tarefa):
    try:
        return processar_arquivo(tarefa)
    except Exception as e:  # registra e segue com os demais arquivos
        erro = {"id": tarefa["id"], "erro": repr(e), "trace": traceback.format_exc()[-2000:]}
        _registrar_erro(erro, "erro.json")
        return erro


def tarefas_pendentes(inv: pd.DataFrame, ordem: str = "dias_aleatorios", prioridade: list[str] | None = None,
                      desde=None, ate=None) -> list[dict]:
    inv = inv.copy()
    if desde is not None:
        inv = inv[inv.inicio >= pd.Timestamp(desde)]
    if ate is not None:
        inv = inv[inv.inicio < pd.Timestamp(ate)]
    feitos = {p.name for p in util.listar_concluidos(config.TRABALHO / "proc")}
    inv = inv[~inv.id.isin(feitos)]
    if ordem == "dias_aleatorios":
        dias = inv.inicio.dt.date.unique()
        rng = np.random.default_rng(config.SEMENTE)
        pos = {d: i for i, d in enumerate(rng.permutation(dias))}
        inv = inv.assign(_o=inv.inicio.dt.date.map(pos)).sort_values(["_o", "inicio"])
    else:
        inv = inv.sort_values("inicio")
    if prioridade:
        inv = pd.concat([inv[inv.id.isin(prioridade)], inv[~inv.id.isin(prioridade)]])
    cols = ["id", "caminho", "inicio", "fim", "dur_s", "sobrepoe_ate"]
    out = []
    for r in inv[cols].itertuples(index=False):
        d = r._asdict()
        d["inicio"] = pd.Timestamp(d["inicio"]).isoformat()
        d["fim"] = pd.Timestamp(d["fim"]).isoformat()
        d["sobrepoe_ate"] = "" if pd.isna(d["sobrepoe_ate"]) else pd.Timestamp(d["sobrepoe_ate"]).isoformat()
        out.append(d)
    return out


def escrever_status(n_feitos, n_total, t0, ultimos, erros):
    dec = time.time() - t0
    taxa = n_feitos / dec if dec > 0 else 0
    falta = (n_total - n_feitos) / taxa / 3600 if taxa > 0 else float("nan")
    txt = (f"PROCESSAMENTO DO ACERVO — Canal do Cavouco\nAtualizado em {datetime.now():%d/%m/%Y %H:%M}\n\n"
           f"Arquivos concluídos nesta execução: {n_feitos} de {n_total}  (erros: {erros})\n"
           f"Ritmo: {taxa * 3600:.1f} arquivos/h — previsão para terminar: {falta:.1f} h\n\n"
           "Pode fechar a janela a qualquer momento; ao rodar de novo, continua de onde parou.\n\n"
           "Últimos arquivos:\n" + "\n".join(ultimos[-10:]) + "\n")
    (config.TRABALHO / "STATUS_PROCESSAMENTO.txt").write_text(txt, encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default=None, help="pasta do modelo OpenVINO (sem modelo: exige --cache)")
    ap.add_argument("--cache", action="store_true",
                    help="só decodifica: grava os quadros diurnos reduzidos num cache por gravação")
    ap.add_argument("--largura-cache", type=int, default=960)
    ap.add_argument("--detectar-cache", action="store_true",
                    help="roda o detector sobre gravações já em cache que ainda não têm det.parquet deste modelo")
    ap.add_argument("--dispositivo", default="GPU")
    ap.add_argument("--processos", type=int, default=3)
    ap.add_argument("--passo-dia", type=int, default=2, help="s entre quadros enviados ao detector (dia)")
    ap.add_argument("--passo-fluxo", type=int, default=10, help="s entre pares de quadros para o fluxo (dia)")
    ap.add_argument("--passo-noite", type=int, default=0,
                    help="s entre pares de quadros para o fluxo à noite (0 = não processa a noite)")
    ap.add_argument("--lote", type=int, default=4)
    ap.add_argument("--conf-min", type=float, default=0.10)
    ap.add_argument("--limite", type=int, default=None, help="processa no máximo N arquivos")
    ap.add_argument("--lista", default=None, help="arquivo texto com ids a processar primeiro")
    ap.add_argument("--so-lista", action="store_true", help="processa apenas os ids da lista")
    ap.add_argument("--desde", default=None); ap.add_argument("--ate", default=None)
    ap.add_argument("--prioridade", default="abaixo", choices=["abaixo", "ociosa", "normal"])
    a = ap.parse_args(argv)
    util.baixar_prioridade(a.prioridade) if a.prioridade != "normal" else None
    if not a.modelo and not a.cache:
        ap.error("informe --modelo ou --cache")
    if a.detectar_cache:
        return main_detectar_cache(a)
    inv = pd.read_csv(config.DADOS / "inventario" / "inventario.csv", parse_dates=["inicio", "fim", "sobrepoe_ate"])
    prior = Path(a.lista).read_text().split() if a.lista else None
    if a.so_lista and prior:
        inv = inv[inv.id.isin(prior)]
    tarefas = tarefas_pendentes(inv, prioridade=prior, desde=a.desde, ate=a.ate)
    if a.limite:
        tarefas = tarefas[:a.limite]
    cfg = {"passo_dia": a.passo_dia, "passo_fluxo": a.passo_fluxo, "passo_noite": a.passo_noite,
           "lote": a.lote, "conf_min": a.conf_min, "cache": a.cache, "largura_cache": a.largura_cache,
           "modelo": str(a.modelo) if a.modelo else None, "prioridade": a.prioridade}
    print(f"{len(tarefas)} arquivos pendentes; {a.processos} processos; modelo {a.modelo}", flush=True)
    t0 = time.time(); feitos = erros = 0; ultimos = []
    with Pool(a.processos, initializer=_iniciar, initargs=(a.modelo, a.dispositivo, cfg)) as pool:
        for r in pool.imap_unordered(_seguro, tarefas):
            if "erro" in r:
                erros += 1
                ultimos.append(f"ERRO {r['id']}: {r['erro'][:120]}")
            elif r.get("sem_quadros"):
                feitos += 1
                continue
            else:
                feitos += 1
                ts = r["tempo_s"]
                ultimos.append(f"{r['id']}  quadros={r['n_decodificados']}  det={r['n_deteccoes']}  "
                               f"tempo={ts['total']}s (decod {ts['decod']}, det {ts['det']}, fluxo {ts['fluxo']})")
            print(ultimos[-1], flush=True)
            escrever_status(feitos, len(tarefas), t0, ultimos, erros)


def main_detectar_cache(a):
    """Detecção na iGPU sobre o cache de quadros (gravações sem det.parquet do modelo pedido)."""
    pend = []
    for pasta in util.listar_concluidos(config.TRABALHO / "proc"):
        if not util.existe(pasta / "cache_quadros.bin"):
            continue
        d = pasta / "det_ok.json"   # modelo comparado pelo nome da pasta: a letra do disco muda entre ligações
        if util.existe(d) and Path(util.tentar(util.ler_json, d).get("modelo") or "").name == Path(a.modelo).name:
            continue
        pend.append(pasta.name)
    if a.limite:
        pend = pend[:a.limite]
    cfg = {"lote": a.lote, "conf_min": a.conf_min, "modelo": str(a.modelo), "prioridade": a.prioridade}
    print(f"{len(pend)} gravações em cache para detectar; modelo {a.modelo}", flush=True)
    t0 = time.time(); feitos = erros = 0; ultimos = []
    with Pool(a.processos, initializer=_iniciar, initargs=(a.modelo, a.dispositivo, cfg)) as pool:
        for r in pool.imap_unordered(_seguro_det, pend):
            if "erro" in r:
                erros += 1; ultimos.append(f"ERRO {r['id']}: {r['erro'][:120]}")
            else:
                feitos += 1; ultimos.append(f"{r['id']}  det={r['n_deteccoes']}  tempo={r['tempo_det_cache_s']}s")
            print(ultimos[-1], flush=True)
            escrever_status(feitos, len(pend), t0, ultimos, erros)


if __name__ == "__main__":
    main()
