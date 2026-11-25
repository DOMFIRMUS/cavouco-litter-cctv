"""Credenciais de serviços externos, lidas de fora do projeto (nunca gravadas no repositório nem em logs).

A chave do Roboflow vem da variável de ambiente ROBOFLOW_API_KEY ou do arquivo privado
~/.chaves/roboflow_api_key.txt, no perfil do usuário (pasta acessível só a ele e ao sistema).
"""
from __future__ import annotations

import os
from pathlib import Path


def chave_roboflow() -> str | None:
    k = os.environ.get("ROBOFLOW_API_KEY")
    if k:
        return k.strip()
    arq = Path.home() / ".chaves" / "roboflow_api_key.txt"
    return arq.read_text(encoding="utf-8").strip() if arq.exists() else None
