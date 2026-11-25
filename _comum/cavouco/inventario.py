"""Inventário do acervo de vídeo.

Varre as raízes do acervo, lê início e fim de cada gravação a partir do nome
do arquivo e remove duplicatas: o mesmo trecho aparece em mais de uma pasta
(cópias de backup e conversões .mp4 do mesmo .dav). Para cada instante fica
uma única gravação, preferindo .dav (original do NVR) ao .mp4 convertido.

Uso:  python -m cavouco.inventario  [--saida DADOS/inventario/inventario.csv]
"""
from __future__ import annotations

import argparse
import os
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import config

# NVR_ch1_main_20240921113508_20240921120000.dav  (às vezes com sufixo "a")
PADRAO_NVR = re.compile(r"NVR_ch(?P<canal>\d+)_main_(?P<ini>\d{14})_(?P<fim>\d{14})[a-z]?\.(?P<ext>dav|mp4)$", re.I)
# SD VIP 3225-Ch.0-SD VIP 3225-2024-07-21-12-00-00.dav  (exportação direta da câmera; só o início)
PADRAO_SDVIP = re.compile(r"(?P<ini>\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})\.(?P<ext>dav|mp4)$", re.I)
EXTENSOES = {".dav", ".mp4"}
PRIORIDADE_EXT = {"dav": 0, "mp4": 1}


def _ler_nome(nome: str) -> dict | None:
    m = PADRAO_NVR.search(nome)
    if m:
        ini = datetime.strptime(m["ini"], "%Y%m%d%H%M%S")
        fim = datetime.strptime(m["fim"], "%Y%m%d%H%M%S")
        return {"inicio": ini, "fim": fim, "formato_nome": "nvr", "ext": m["ext"].lower()}
    m = PADRAO_SDVIP.search(nome)
    if m:
        ini = datetime.strptime(m["ini"], "%Y-%m-%d-%H-%M-%S")
        return {"inicio": ini, "fim": pd.NaT, "formato_nome": "sdvip", "ext": m["ext"].lower()}
    return None


def varrer(raizes: list[Path] | None = None) -> pd.DataFrame:
    """Lista todas as gravações com tempo legível no nome."""
    raizes = raizes or config.ACERVO
    linhas, sem_tempo = [], []
    for raiz in raizes:
        for pasta, _, arquivos in os.walk(raiz):
            if "$RECYCLE" in pasta or ".Trash" in pasta:
                continue
            for nome in arquivos:
                if Path(nome).suffix.lower() not in EXTENSOES:
                    continue
                caminho = os.path.join(pasta, nome)
                info = _ler_nome(nome)
                if info is None:
                    sem_tempo.append(caminho)
                    continue
                info.update(caminho=caminho, bytes=os.path.getsize(caminho))
                linhas.append(info)
    df = pd.DataFrame(linhas)
    df.attrs["sem_tempo"] = sem_tempo
    return df


def deduplicar(df: pd.DataFrame) -> pd.DataFrame:
    """Mantém uma gravação por intervalo e marca sobreposições residuais.

    Duplicatas exatas (mesmo início e fim) ficam com a de maior prioridade
    (.dav antes de .mp4; depois o maior arquivo). Sobreposições parciais entre
    gravações distintas são raras (cortes do NVR); a posterior é recortada no
    processamento a partir de ``sobrepoe_ate``.
    """
    d = df[df.formato_nome == "nvr"].copy()
    d["prio"] = d.ext.map(PRIORIDADE_EXT)
    d = d.sort_values(["inicio", "fim", "prio", "bytes"], ascending=[True, True, True, False])
    d["duplicata"] = d.duplicated(["inicio", "fim"], keep="first")
    u = d[~d.duplicata].drop(columns=["prio", "duplicata"]).reset_index(drop=True)
    u["dur_s"] = (u.fim - u.inicio).dt.total_seconds()
    fim_anterior = u.fim.cummax().shift(1)
    u["sobrepoe_ate"] = fim_anterior.where(fim_anterior > u.inicio)
    u["id"] = u.inicio.dt.strftime("%Y%m%d%H%M%S") + "_" + u.fim.dt.strftime("%Y%m%d%H%M%S")
    return u


def resumo_mensal(u: pd.DataFrame) -> pd.DataFrame:
    g = u.assign(mes=u.inicio.dt.to_period("M"), h=u.dur_s / 3600, dia=u.inicio.dt.date)
    return g.groupby("mes").agg(arquivos=("id", "size"), horas=("h", "sum"),
                                dias=("dia", "nunique"), gb=("bytes", lambda b: b.sum() / 1e9)).round(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--saida", default=str(config.DADOS / "inventario" / "inventario.csv"))
    a = ap.parse_args(argv)
    bruto = varrer()
    u = deduplicar(bruto)
    saida = Path(a.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    u.to_csv(saida, index=False)
    resumo = resumo_mensal(u)
    resumo.to_csv(saida.with_name("inventario_resumo_mensal.csv"))
    with open(saida.with_name("inventario_sem_tempo.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(bruto.attrs["sem_tempo"]))
    print(f"{len(bruto)} gravações com tempo no nome; {len(u)} únicas; "
          f"{u.dur_s.sum() / 3600:.1f} h; {u.bytes.sum() / 1e12:.2f} TB")
    print(resumo.to_string())


if __name__ == "__main__":
    main()
