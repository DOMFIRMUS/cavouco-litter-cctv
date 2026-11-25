"""Caminhos e constantes do projeto.

Os caminhos podem ser trocados por variáveis de ambiente, para rodar o pacote
noutro computador sem editar o código:

- ``CAVOUCO_ACERVO``  raízes do acervo de vídeo, separadas por ``;``
- ``CAVOUCO_TRABALHO`` pasta de saídas pesadas (detecções, trilhas, caches)

Sem elas, o acervo e as saídas pesadas ficam no disco USB de dados (Seagate
Expansion), achado pela pasta ``CAVOUCO_PROCESSAMENTO\\proc``: a letra desse
disco muda conforme a ordem em que os discos são ligados (E: até 02/11/2026,
G: em 03/11/2026). Caminhos gravados com a letra antiga (inventário,
checkpoints) passam por ``no_disco_atual``.
"""
from __future__ import annotations

import os
from pathlib import Path
from zoneinfo import ZoneInfo


def _discos_fixos() -> list[str]:
    """Letras dos discos fixos, em ordem (os HDs USB aparecem como fixos; o leitor de cartões vazio, não)."""
    if os.name != "nt":
        return []
    import ctypes
    k = ctypes.windll.kernel32
    mascara = k.GetLogicalDrives()
    letras = [chr(65 + i) for i in range(26) if mascara >> i & 1]
    return [x for x in letras if k.GetDriveTypeW(f"{x}:\\") == 3]


def _achar_disco_dados() -> str:
    for letra in _discos_fixos():
        if Path(f"{letra}:\\CAVOUCO_PROCESSAMENTO\\proc").is_dir():
            return f"{letra}:"
    return "E:"


# --- pastas ---------------------------------------------------------------
PROJETO = Path(__file__).resolve().parents[2]          # .../09_MONITORAMENTO_LIXO_CAVOUCO
COMUM = PROJETO / "_comum"
DADOS = PROJETO / "DADOS"
ARTIGO1 = PROJETO / "ARTIGO_1_DETECCAO_RASTREAMENTO"
ARTIGO2 = PROJETO / "ARTIGO_2_DINAMICA_TEMPORAL"

DISCO_DADOS = _achar_disco_dados()
ACERVO = [Path(p) for p in os.environ.get(
    "CAVOUCO_ACERVO", rf"{DISCO_DADOS}\Imagens;{DISCO_DADOS}\Coding\Images").split(";") if p]
TRABALHO = Path(os.environ.get("CAVOUCO_TRABALHO") or rf"{DISCO_DADOS}\CAVOUCO_PROCESSAMENTO")


def no_disco_atual(caminho: str | Path) -> str:
    """Caminho gravado quando o disco de dados tinha outra letra -> o mesmo caminho no disco atual, se existir."""
    p = Path(caminho)
    if p.drive and p.drive.upper() != DISCO_DADOS and not p.exists():
        q = Path(DISCO_DADOS + "\\", *p.parts[1:])
        if q.exists():
            return str(q)
    return str(caminho)

# --- câmera ---------------------------------------------------------------
# O NVR grava 1 quadro por segundo, 1920x1080, HEVC só com quadros intra
# (cada pacote é um quadro-chave), em arquivos de ~30 min nomeados
# NVR_ch1_main_<início AAAAMMDDhhmmss>_<fim>.dav. O horário do nome e o da
# legenda gravada na imagem são a hora local do Recife.
FPS = 1.0
LARGURA, ALTURA = 1920, 1080
FUSO = ZoneInfo("America/Recife")                      # UTC-3, sem horário de verão desde 2019

# Coordenadas aproximadas da câmera (campus da UFPE, Canal do Cavouco). Usadas em
# três lugares: nascer/pôr do sol (sol.nascer_por); consulta da chuva ao Open-Meteo
# (externos.era5_openmeteo, que devolveu o ponto de grade do ECMWF IFS 8,0492° S,
# 34,9231° W); e latitude do ajuste harmônico da maré no UTide (externos.ajustar_mare
# e constantes_por_ano, correções nodais). Precisão de ~1 km basta para o sol e a
# maré; mudar estes valores pode mudar o ponto de grade do Open-Meteo, mas a chuva
# vem do cache de 25/10/2026, que não é baixado de novo.
LATITUDE, LONGITUDE = -8.05, -34.95

SEMENTE = 20261025
