"""Leitura da legenda de data e hora gravada pela câmera (OSD).

A câmera escreve ``DD/MM/AAAA hh:mm:ss`` no canto inferior direito, em fonte
branca com contorno preto e dígitos de largura fixa (célula de 21 px e passo
de 24 px em 1920x1080). O leitor recorta as 14 células de dígitos e classifica
cada uma por correlação normalizada com gabaritos extraídos do próprio acervo
(quadros de horário conhecido), na mesma escala da imagem a ler, restringindo
os dígitos possíveis em cada posição (dia 0–3, mês 0–1, minuto e segundo 0–5,
ano fixo quando conhecido). Serve para:

- datar as imagens do conjunto anotado do Roboflow (exportadas em 640x640,
  sem data no nome) e localizar no acervo o quadro original 1920x1080;
- conferir o relógio do NVR (nome do arquivo × legenda).

A legenda fica atrasada em relação ao horário deduzido do nome do arquivo
(quadro 0 de um arquivo iniciado às 14:00:00 mostra 13:59:59); o atraso de
cada arquivo é estimado por ``estimar_atraso``.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import cv2
import numpy as np

# início (x) de cada célula de dígito em 1920x1080: DD MM AAAA hh mm ss
X_CELULAS = [1498, 1522, 1559, 1583, 1620, 1644, 1668, 1692, 1727, 1751, 1786, 1810, 1845, 1869]
LARG_CELULA = 21
Y0, Y1 = 1017, 1054
TODOS = "0123456789"
PERMITIDOS = ["0123", TODOS, "01", TODOS, "2", "0", "2", TODOS, "012", TODOS, "012345", TODOS, "012345", TODOS]


def _celulas(img: np.ndarray, folga: int = 0) -> list[np.ndarray]:
    """Recorta as células na escala da imagem (qualquer tamanho, inclusive esticada)."""
    h, w = img.shape[:2]
    sx, sy = w / 1920.0, h / 1080.0
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    y0, y1 = int(round(Y0 * sy)), int(round(Y1 * sy))
    out = []
    for x in X_CELULAS:
        x0 = int(np.floor(x * sx)) - folga
        x1 = int(np.ceil((x + LARG_CELULA) * sx)) + folga
        out.append(g[max(0, y0 - folga):min(h, y1 + folga), max(0, x0):min(w, x1)].astype(np.float32))
    return out


def texto(dt: datetime) -> str:
    return dt.strftime("%d%m%Y%H%M%S")


def _norm(c: np.ndarray) -> np.ndarray:
    c = c - c.mean()
    n = np.linalg.norm(c)
    return (c / n if n > 0 else c).astype(np.float32)


class LeitorOSD:
    """Classificador de dígitos por gabaritos, para uma escala de imagem."""

    def __init__(self, largura: int, altura: int, interp=cv2.INTER_AREA, jpeg: int | None = 80):
        self.tam = (largura, altura)
        self.interp, self.jpeg = interp, jpeg
        self.gab: dict[str, list[np.ndarray]] = {d: [] for d in TODOS}

    def preparar(self, img_full: np.ndarray) -> np.ndarray:
        """Leva um quadro 1920x1080 à escala e à compressão das imagens a ler."""
        img = cv2.resize(img_full, self.tam, interpolation=self.interp)
        if self.jpeg:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg])
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img

    def adicionar(self, img_full: np.ndarray, legenda: str, celulas: range | None = None):
        """Acrescenta gabaritos a partir de um quadro cuja legenda (14 dígitos) é conhecida."""
        cels = _celulas(self.preparar(img_full))
        for i in celulas or range(14):
            self.gab[legenda[i]].append(_norm(cels[i]))

    def _pontuar(self, cel: np.ndarray, digitos: str, topk: int = 3) -> dict[str, float]:
        out = {}
        for d in digitos:
            rs = []
            for g in self.gab[d]:
                if cel.shape[0] < g.shape[0] or cel.shape[1] < g.shape[1]:
                    continue
                rs.append(float(cv2.matchTemplate(cel, g, cv2.TM_CCOEFF_NORMED).max()))
            if rs:
                rs.sort(reverse=True)
                out[d] = float(np.mean(rs[:topk]))
        return out

    def ler_digitos(self, img: np.ndarray, ano: str | None = None) -> tuple[str, np.ndarray, np.ndarray]:
        """Devolve os 14 dígitos lidos, a pontuação do vencedor e a margem para o 2º."""
        if img.shape[1] != self.tam[0] or img.shape[0] != self.tam[1]:
            img = cv2.resize(img, self.tam, interpolation=cv2.INTER_AREA)
        perm = list(PERMITIDOS)
        if ano:
            perm[4:8] = list(ano)
        cels = _celulas(img, folga=1)
        txt, conf, marg = [], [], []
        for cel, digs in zip(cels, perm):
            p = self._pontuar(cel, digs)
            if not p:
                txt.append("?"); conf.append(-1.0); marg.append(0.0)
                continue
            ordem = sorted(p.items(), key=lambda kv: -kv[1])
            txt.append(ordem[0][0]); conf.append(ordem[0][1])
            marg.append(ordem[0][1] - ordem[1][1] if len(ordem) > 1 else 1.0)
        return "".join(txt), np.array(conf), np.array(marg)

    def ler(self, img: np.ndarray, ano: str | None = None) -> tuple[datetime | None, float, float]:
        txt, conf, marg = self.ler_digitos(img, ano)
        try:
            dt = datetime.strptime(txt, "%d%m%Y%H%M%S")
        except ValueError:
            return None, float(conf.min()), float(marg.min())
        return dt, float(conf.min()), float(marg.min())


def construir_leitor(inventario, largura: int, altura: int, n_arquivos: int = 45,
                     semente: int = 5, ano: str | None = None, **kw) -> LeitorOSD:
    """Gera gabaritos a partir de ``n_arquivos`` gravações sorteadas do inventário.

    Etapa 1: células de data, hora e minuto (que não dependem do atraso da
    legenda) de quadros do meio do minuto. Etapa 2: estima o atraso de cada
    arquivo e acrescenta as células de segundos.
    """
    from . import video
    leitor = LeitorOSD(largura, altura, **kw)
    seqs = []
    for i, r in enumerate(inventario.sample(n_arquivos, random_state=semente).itertuples()):
        k0 = 25 + (i * 3) % 10
        qs = list(video.ler(r.caminho, r.inicio.to_pydatetime(), passo=1, primeiro=k0, maximo=10))
        if len(qs) == 10:
            seqs.append(qs)
            leitor.adicionar(qs[0].imagem, texto(qs[0].instante), celulas=range(12))
    for qs in seqs:
        a = estimar_atraso(leitor, qs, ano=ano)
        for q in qs[::2]:
            leitor.adicionar(q.imagem, texto(q.instante + timedelta(seconds=a)), celulas=range(12, 14))
    return leitor


def estimar_atraso(leitor: LeitorOSD, quadros, ano: str | None = None, candidatos=(0, -1, -2, 1)) -> int:
    """Atraso (s) da legenda em relação ao instante deduzido do nome do arquivo.

    ``quadros`` é uma sequência de ``video.Quadro`` consecutivos; escolhe o
    atraso cujo texto previsto concorda com mais dígitos lidos.
    """
    lidos = [leitor.ler_digitos(leitor.preparar(q.imagem), ano)[0] for q in quadros]
    melhor, acertos_max = 0, -1
    for a in candidatos:
        ac = sum(sum(x == y for x, y in zip(l, texto(q.instante + timedelta(seconds=a))))
                 for l, q in zip(lidos, quadros))
        if ac > acertos_max:
            melhor, acertos_max = a, ac
    return melhor
