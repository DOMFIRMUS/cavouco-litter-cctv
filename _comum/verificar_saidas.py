"""Confere a integridade das saídas do processamento do acervo (TRABALHO/proc/<AAAAMM>/<id>/).

Lê os metadados de quadros.parquet e det.parquet (sem carregar os dados) e o tamanho do cache de
quadros. Uma gravação com saída ilegível — p. ex. truncada por desconexão do disco USB — tem o
ok.json e o det_ok.json renomeados para *.corrompido, para que a próxima passada do acervo a refaça.

Uso:  python verificar_saidas.py            (só lista)
      python verificar_saidas.py --marcar   (lista e marca para reprocessar)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cavouco import config, util  # noqa: E402


def _momentaneo(e: Exception) -> bool:
    return isinstance(e, OSError) and util._transitorio(e)


def problemas(pasta: Path) -> list[str]:
    """Defeitos das saídas de uma gravação. Erro momentâneo de E/S (falta de memória ao Windows) que persiste nas
    novas tentativas é relançado: não é saída corrompida, e marcá-la faria refazer uma gravação íntegra."""
    out = []
    try:
        meta = util.tentar(util.ler_json, pasta / "ok.json")
    except Exception as e:
        if _momentaneo(e):
            raise
        return [f"ok.json ilegível: {e!r}"[:200]]
    if meta.get("sem_quadros"):
        return out
    for nome in ("quadros.parquet", "det.parquet"):
        arq = pasta / nome
        if nome == "det.parquet" and not util.existe(arq):
            continue                                   # detecção ainda pendente: não é corrupção
        try:
            util.tentar(pq.read_metadata, arq)
        except Exception as e:
            if _momentaneo(e):
                raise
            out.append(f"{nome}: {e!r}"[:200])
    cache, idx = pasta / "cache_quadros.bin", pasta / "cache_idx.npy"
    if util.existe(cache):
        # cache_idx: (k, deslocamento, tamanho) de cada JPEG; o último tem de terminar no fim do arquivo
        try:
            ix = util.tentar(np.load, idx).reshape(-1, 3)
            fim = int(ix[-1, 1] + ix[-1, 2]) if len(ix) else 0
            tam = util.tentar(cache.stat).st_size
            if fim != tam:
                out.append(f"cache_quadros.bin com {tam} bytes; o índice indica {fim}")
        except Exception as e:
            if _momentaneo(e):
                raise
            out.append(f"cache_idx.npy: {e!r}"[:200])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--marcar", action="store_true")
    a = ap.parse_args()
    oks = util.listar_concluidos(config.TRABALHO / "proc")
    ruins, sem_conferir = {}, []
    for pasta in oks:
        try:
            p = problemas(pasta)
        except OSError:                                # erro momentâneo de E/S persistente: não marca
            sem_conferir.append(pasta.name)
            continue
        if p:
            ruins[pasta.name] = p
    print(f"{len(oks)} gravações conferidas; {len(ruins)} com saída ilegível; "
          f"{len(sem_conferir)} sem conferir (erro de E/S momentâneo)")
    for i, p in ruins.items():
        print(" ", i, "|", "; ".join(p))
    if a.marcar:
        for i in ruins:
            pasta = config.TRABALHO / "proc" / i[:6] / i
            for nome in ("ok.json", "det_ok.json"):
                if (pasta / nome).exists():
                    (pasta / nome).replace(pasta / (nome + ".corrompido"))
        print(f"{len(ruins)} marcadas para reprocessar")
    util.salvar_json(ruins, config.TRABALHO / "saidas_corrompidas.json")


if __name__ == "__main__":
    main()
