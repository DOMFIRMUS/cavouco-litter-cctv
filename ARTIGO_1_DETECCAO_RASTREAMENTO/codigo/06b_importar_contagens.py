"""Copia as contagens manuais exportadas pela ferramenta (06) da pasta Downloads para
DADOS/validacao_contagem/<anotador>/, onde 07_validar_contagens.py as lê.

Arquivos aceitos: contagem_TODOS_<anotador>.csv (tudo de uma vez; o navegador pode acrescentar " (1)",
" (2)"... a exportações repetidas) e T??_<id>_<anotador>.csv (um trecho). Nada é apagado de Downloads;
o arquivo copiado recebe a data de modificação no nome para que exportações sucessivas não se sobrescrevam.

Uso:  python 06b_importar_contagens.py [--origem ~/Downloads]
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config  # noqa: E402

DIR_MANUAL = config.DADOS / "validacao_contagem"
PADRAO = re.compile(r"^(contagem_TODOS|T\d\d_\d{12})_(.+?)( \(\d+\))?\.csv$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--origem", default=str(Path.home() / "Downloads"))
    a = ap.parse_args()
    n = 0
    for f in sorted(Path(a.origem).glob("*.csv")):
        m = PADRAO.match(f.name)
        if not m:
            continue
        try:
            cab = pd.read_csv(f, nrows=0).columns.tolist()
        except Exception:
            continue
        if cab[:4] != ["trecho", "id_gravacao", "k0", "quadro"]:
            continue
        anot = re.sub(r"[^\w-]", "_", m.group(2))
        destino = DIR_MANUAL / anot
        destino.mkdir(parents=True, exist_ok=True)
        carimbo = datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
        alvo = destino / f"{m.group(1)}_{anot}_{carimbo}.csv"
        if not alvo.exists():
            shutil.copy2(f, alvo)
            n += 1
            print("copiado:", f.name, "->", alvo.relative_to(config.PROJETO))
    print(f"{n} arquivo(s) novo(s)")


if __name__ == "__main__":
    main()
