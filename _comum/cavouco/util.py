"""Utilidades pequenas compartilhadas pelos scripts."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Erros momentâneos do disco USB (exFAT) quando falta memória ao Windows: "recursos insuficientes" (WinError 1450,
# que o os e o pyarrow relatam como errno 22) e "dispositivo não está pronto" (21). Em 03/11/2026, com a RAM
# esgotada, ~10 % das listagens de pasta falharam assim; o glob e o Path.exists do Python os engolem e devolvem
# "não existe", o que fez gravações prontas parecerem pendentes e tirou ~3 % das gravações da série de 02/11.
_TRANSITORIOS = (1450, 21)


def _transitorio(e: OSError) -> bool:
    return not isinstance(e, FileNotFoundError) and (
        getattr(e, "winerror", None) in _TRANSITORIOS or e.errno == 22 or "1450" in str(e))


def tentar(f, *args, tentativas: int = 8, espera: float = 0.5, **kw):
    """f(*args, **kw), repetida com espera crescente em erro momentâneo de E/S (ver ``_TRANSITORIOS``)."""
    for i in range(tentativas):
        try:
            return f(*args, **kw)
        except OSError as e:
            if not _transitorio(e) or i == tentativas - 1:
                raise
            time.sleep(espera * (i + 1))


def existe(caminho: str | Path) -> bool:
    """Como Path.exists, mas um erro momentâneo de E/S não vira "não existe"."""
    try:
        tentar(os.stat, caminho)
        return True
    except FileNotFoundError:
        return False


def _entradas(pasta) -> list:
    with os.scandir(pasta) as it:
        return list(it)


def listar_concluidos(proc: str | Path) -> list[Path]:
    """Pastas proc/<AAAAMM>/<id>/ com ok.json, em ordem; no lugar de glob("*/*/ok.json"), que pula em silêncio as
    pastas que falham ao listar. Um erro que persiste nas novas tentativas interrompe."""
    if not existe(proc):
        return []
    out = []
    for mes in sorted(e.path for e in tentar(_entradas, proc) if e.is_dir()):
        for pasta in sorted(e.path for e in tentar(_entradas, mes) if e.is_dir()):
            if any(e.name == "ok.json" for e in tentar(_entradas, pasta)):
                out.append(Path(pasta))
    return out


def baixar_prioridade(nivel: str = "abaixo") -> None:
    """Reduz a prioridade do processo para não disputar CPU com outros cálculos.

    ``nivel``: "abaixo" (BelowNormal) ou "ociosa" (Idle). No Windows os
    processos filhos (multiprocessing) herdam a classe de prioridade.
    """
    try:
        import psutil
        p = psutil.Process(os.getpid())
        if sys.platform == "win32":
            p.nice(psutil.IDLE_PRIORITY_CLASS if nivel == "ociosa" else psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            p.nice(19 if nivel == "ociosa" else 10)
    except Exception:
        pass


def salvar_json(obj, caminho: str | Path) -> None:
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_suffix(caminho.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, caminho)


def ler_json(caminho: str | Path):
    with open(caminho, encoding="utf-8") as fh:
        return json.load(fh)
