"""Leitura das gravações do NVR.

Os .dav do NVR trazem HEVC 1920x1080 a 1 qps em que todo pacote é quadro-chave
(intra). Por isso dá para pular quadros sem decodificá-los: o demultiplexador
lê os pacotes (milhares por segundo) e só os quadros pedidos vão ao
decodificador. Com OpenCV isso não é possível (``grab()`` decodifica tudo e a
busca por posição relê o arquivo desde o início no demuxer ``dhav``), então o
leitor usa PyAV quando disponível e recai no OpenCV caso contrário.

O instante de cada quadro é o início do arquivo (do nome) + índice do quadro,
porque o NVR grava a taxa fixa de 1 qps; ``verificar_relogio`` confere isso
contra a duração indicada no nome.

A decodificação usa, quando disponível, o decodificador de vídeo da iGPU
(DXVA2 por padrão; variável de ambiente ``CAVOUCO_HW`` = dxva2, d3d11va ou
nenhum). No notebook do projeto ela gasta ~6 ms de CPU por quadro contra
~40 ms em software, com imagens idênticas bit a bit; se a abertura com
aceleração falhar, o leitor recai na decodificação em software.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterator

import numpy as np

try:
    import av  # PyAV
    av.logging.set_level(av.logging.ERROR)
except Exception:                                   # pragma: no cover - sem PyAV
    av = None

import cv2

from . import config

HW = os.environ.get("CAVOUCO_HW", "dxva2").lower()


def _abrir(caminho: str):
    """Abre o contêiner com decodificação por hardware, se possível; senão em software; senão None."""
    if av is None:
        return None
    if HW not in ("", "nenhum", "none"):
        try:
            from av.codec.hwaccel import HWAccel
            return av.open(caminho, hwaccel=HWAccel(device_type=HW, allow_software_fallback=True))
        except Exception:
            pass
    try:
        return av.open(caminho)
    except av.error.FFmpegError:
        return None              # cabeçalho que o PyAV recusa: o chamador tenta o demuxer do OpenCV


@dataclass
class Quadro:
    indice: int            # índice do quadro no arquivo (0, 1, 2...)
    instante: datetime     # hora local
    imagem: np.ndarray     # BGR uint8 (ou cinza, se pedido)


def ler(caminho: str, inicio: datetime, passo: int = 1, primeiro: int = 0,
        maximo: int | None = None, escala: float = 1.0, cinza: bool = False,
        threads: int = 1) -> Iterator[Quadro]:
    """Itera sobre os quadros ``primeiro, primeiro+passo, ...`` do arquivo.

    ``escala`` < 1 reduz a imagem logo após a decodificação (economiza memória
    e tempo nas etapas seguintes). ``threads`` é o número de threads do
    decodificador HEVC; no processamento em lote usa-se 1 thread por processo
    e vários processos em paralelo.
    """
    caminho = config.no_disco_atual(caminho)   # inventário gravado com outra letra do disco de dados
    cont = _abrir(caminho)
    if cont is not None:
        yield from _ler_pyav(cont, inicio, passo, primeiro, maximo, escala, cinza, threads)
        return
    yield from _ler_opencv(caminho, inicio, passo, primeiro, maximo, escala, cinza)


def _converter(img: np.ndarray, escala: float, cinza: bool) -> np.ndarray:
    if escala != 1.0:
        img = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    if cinza and img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _ler_pyav(cont, inicio, passo, primeiro, maximo, escala, cinza, threads):
    with cont:
        st = cont.streams.video[0]
        ctx = st.codec_context
        ctx.thread_count = threads
        k = -1
        entregues = 0
        for pacote in cont.demux(st):
            if pacote.size == 0:
                continue
            k += 1
            if k < primeiro or (k - primeiro) % passo:
                continue
            try:
                quadros = ctx.decode(pacote)
            except av.error.InvalidDataError:
                continue
            for q in quadros:
                img = q.to_ndarray(format="gray" if cinza else "bgr24")
                if escala != 1.0:
                    img = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
                yield Quadro(k, inicio + timedelta(seconds=k), img)
                entregues += 1
            if maximo is not None and entregues >= maximo:
                return


def _ler_opencv(caminho, inicio, passo, primeiro, maximo, escala, cinza):
    cap = cv2.VideoCapture(caminho, cv2.CAP_FFMPEG)
    k = -1
    entregues = 0
    try:
        while True:
            if not cap.grab():
                return
            k += 1
            if k < primeiro or (k - primeiro) % passo:
                continue
            ok, img = cap.retrieve()
            if not ok:
                continue
            yield Quadro(k, inicio + timedelta(seconds=k), _converter(img, escala, cinza))
            entregues += 1
            if maximo is not None and entregues >= maximo:
                return
    finally:
        cap.release()


def contar_pacotes(caminho: str) -> int:
    """Número de quadros do arquivo, contando pacotes (sem decodificar)."""
    caminho = config.no_disco_atual(caminho)
    if av is not None:
        try:
            with av.open(caminho) as cont:
                st = cont.streams.video[0]
                return sum(1 for p in cont.demux(st) if p.size)
        except av.error.FFmpegError:
            pass
    cap = cv2.VideoCapture(caminho, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_FORMAT, -1)
    n = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            return n
        n += 1


def iterar_indices(caminho: str, inicio: datetime, quer, tamanho: tuple[int, int] | None = None) -> Iterator[Quadro]:
    """Como ``ler_indices``, mas entrega os quadros em ordem, um a um (pouca memória).

    ``quer`` é uma função índice -> bool ou um conjunto de índices.
    ``tamanho`` (largura, altura) reduz a imagem já na conversão de cor
    (swscale, interpolação por área), bem mais barato que converter o quadro
    1920x1080 e redimensionar depois.
    """
    teste = quer if callable(quer) else (lambda k, s=set(quer): k in s)
    caminho = config.no_disco_atual(caminho)
    if av is not None:
        cont = _abrir(caminho)
        if cont is not None:
            with cont:
                st = cont.streams.video[0]
                ctx = st.codec_context
                ctx.thread_count = 1
                k = -1
                for pacote in cont.demux(st):
                    if pacote.size == 0:
                        continue
                    k += 1
                    if not teste(k):
                        continue
                    try:
                        for q in ctx.decode(pacote):
                            if tamanho:
                                img = q.to_ndarray(width=tamanho[0], height=tamanho[1], format="bgr24",
                                                   interpolation="AREA")
                            else:
                                img = q.to_ndarray(format="bgr24")
                            yield Quadro(k, inicio + timedelta(seconds=k), img)
                    except av.error.InvalidDataError:
                        continue
            return
    cap = cv2.VideoCapture(caminho, cv2.CAP_FFMPEG)
    k = -1
    try:
        while cap.grab():
            k += 1
            if teste(k):
                ok, img = cap.retrieve()
                if ok:
                    if tamanho:
                        img = cv2.resize(img, tamanho, interpolation=cv2.INTER_AREA)
                    yield Quadro(k, inicio + timedelta(seconds=k), img)
    finally:
        cap.release()


def ler_indices(caminho: str, inicio: datetime, indices, escala: float = 1.0) -> dict[int, Quadro]:
    """Decodifica só os quadros de ``indices`` (conjunto arbitrário) numa passada."""
    alvo = sorted(set(int(i) for i in indices))
    if not alvo:
        return {}
    out: dict[int, Quadro] = {}
    caminho = config.no_disco_atual(caminho)
    if av is not None:
        cont = _abrir(caminho)
        if cont is not None:
            with cont:
                st = cont.streams.video[0]
                ctx = st.codec_context
                quer = set(alvo)
                k = -1
                for pacote in cont.demux(st):
                    if pacote.size == 0:
                        continue
                    k += 1
                    if k > alvo[-1]:
                        break
                    if k not in quer:
                        continue
                    try:
                        for q in ctx.decode(pacote):
                            img = q.to_ndarray(format="bgr24")
                            out[k] = Quadro(k, inicio + timedelta(seconds=k), _converter(img, escala, False))
                    except av.error.InvalidDataError:
                        continue
            return out
    for q in _ler_opencv(caminho, inicio, 1, alvo[0], alvo[-1] - alvo[0] + 1, escala, False):
        if q.indice in alvo:
            out[q.indice] = q
    return out


def quadro_em(caminho: str, inicio: datetime, indice: int, escala: float = 1.0) -> Quadro | None:
    """Decodifica um único quadro pelo índice (barato: os quadros são intra)."""
    for q in ler(caminho, inicio, passo=1, primeiro=indice, maximo=1, escala=escala):
        return q
    return None


def verificar_relogio(n_quadros: int, dur_s: float, tolerancia: float = 0.02) -> bool:
    """Confere se o número de quadros bate com 1 qps × duração do nome."""
    if dur_s <= 0:
        return False
    return abs(n_quadros - dur_s) <= max(3, tolerancia * dur_s)
