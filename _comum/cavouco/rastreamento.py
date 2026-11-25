"""Rastreamento multiobjeto para vídeo de baixa taxa de quadros (0,2–1 qps).

A 1 qps um objeto flutuante de 20–80 px desloca-se dezenas de pixels entre
quadros, de modo que as caixas de quadros consecutivos raramente se
sobrepõem e a associação por IoU (SORT, ByteTrack) fragmenta as trilhas. O
rastreador proposto (``RastreadorDeriva``) associa por distância de
Mahalanobis num filtro de Kalman de velocidade constante, com:

- priori de velocidade: trilhas novas nascem com a velocidade da deriva
  superficial (mediana das trilhas confirmadas recentes ou fluxo óptico
  fornecido pelo chamador), em vez de velocidade nula;
- associação em dois estágios (detecções de alta confiança primeiro, depois
  as de baixa confiança, como no ByteTrack), por algoritmo húngaro;
- termo de consistência de tamanho no custo.

Comparativos implementados com a mesma interface: ``RastreadorIoU`` (SORT:
Kalman sobre a caixa e custo 1 − IoU), ``RastreadorCentroide`` (vizinho mais
próximo sem modelo de movimento) e ``RastreadorByteTrack`` (implementação do
Ultralytics).

Interface comum: ``atualizar(t, deteccoes, deriva=None)`` a cada quadro
processado, com ``t`` em segundos e ``deteccoes`` (N, 6) = x1, y1, x2, y2,
conf, classe; ``finalizar()`` devolve todas as trilhas confirmadas.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

CHI2_2_99 = 9.21


@dataclass
class Trilha:
    id: int
    t: list = field(default_factory=list)       # instantes (s)
    caixas: list = field(default_factory=list)  # x1, y1, x2, y2
    conf: list = field(default_factory=list)
    cls: list = field(default_factory=list)
    x: np.ndarray | None = None                 # estado (cx, cy, vx, vy)
    P: np.ndarray | None = None
    faltas: int = 0
    t_ultimo: float = 0.0
    confirmada: bool = False
    extra: list = field(default_factory=list)

    def tamanho(self) -> float:
        b = self.caixas[-1]
        return float(np.sqrt(max(1.0, (b[2] - b[0]) * (b[3] - b[1]))))

    def como_dict(self) -> dict:
        c = np.asarray(self.caixas, float)
        d = {"id": self.id, "t": np.asarray(self.t, float), "cx": (c[:, 0] + c[:, 2]) / 2,
             "cy": (c[:, 1] + c[:, 3]) / 2, "w": c[:, 2] - c[:, 0], "h": c[:, 3] - c[:, 1],
             "conf": np.asarray(self.conf, float), "cls": np.asarray(self.cls, int)}
        if len(self.extra) == len(self.t):
            d["extra"] = np.asarray(self.extra, float)
        return d


def _centros(d: np.ndarray) -> np.ndarray:
    return np.stack([(d[:, 0] + d[:, 2]) / 2, (d[:, 1] + d[:, 3]) / 2], 1)


def _tam(d: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(1.0, (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])))


class _Base:
    def __init__(self, conf_alta=0.35, conf_baixa=0.12, min_acertos=3, idade_max=8.0):
        self.conf_alta, self.conf_baixa = conf_alta, conf_baixa
        self.min_acertos, self.idade_max = min_acertos, idade_max
        self.ativas: list[Trilha] = []
        self.terminadas: list[Trilha] = []
        self._prox = 1

    def _nova(self, t, det) -> Trilha:
        tr = Trilha(self._prox)
        self._prox += 1
        self._registrar(tr, t, det)
        return tr

    def _registrar(self, tr: Trilha, t, det):
        tr.t.append(t); tr.caixas.append(det[:4].tolist()); tr.conf.append(float(det[4])); tr.cls.append(int(det[5]))
        if len(det) > 6:                    # coluna extra (ex.: id verdadeiro na simulação)
            tr.extra.append(float(det[6]))
        tr.t_ultimo = t; tr.faltas = 0
        if len(tr.t) >= self.min_acertos:
            tr.confirmada = True

    def _aposentar(self, t):
        vivas = []
        for tr in self.ativas:
            if t - tr.t_ultimo > self.idade_max:
                if len(tr.t) >= 2:          # fragmentos curtos ficam para a costura
                    self.terminadas.append(tr)
            else:
                vivas.append(tr)
        self.ativas = vivas

    def finalizar(self, min_det: int | None = None) -> list[dict]:
        """Trilhas com pelo menos ``min_det`` detecções (padrão: ``min_acertos``).

        Use ``min_det=2`` para entregar também fragmentos curtos a ``costurar``.
        """
        self.terminadas.extend(tr for tr in self.ativas if len(tr.t) >= 2)
        self.ativas = []
        m = self.min_acertos if min_det is None else min_det
        return [tr.como_dict() for tr in sorted(self.terminadas, key=lambda z: z.id) if len(tr.t) >= m]


class RastreadorDeriva(_Base):
    """Kalman de velocidade constante + Mahalanobis + priori da deriva superficial.

    sigma_acel = 6 px/s², sigma_v0 = 25 px/s e desvio_max_rel = 4 lados de caixa foram escolhidos em 30/10/2026
    numa grade sobre as trajetórias humanas dos vídeos de TREINO do PROSHEA (07c_ajustar_rastreador.py, F1 médio
    a 1–3 s); a calibração anterior (1 px/s², 12 px/s, sem teto, ajustada no experimento sintético de trajetórias
    retas) deixava o filtro rígido demais, e sem o teto as trilhas sem detecção capturavam o item seguinte."""

    def __init__(self, sigma_acel=6.0, sigma_v0=25.0, sigma_med_rel=0.15, sigma_med_min=2.0,
                 peso_tamanho=2.0, usar_deriva=True, desvio_max_rel=4.0, **kw):
        super().__init__(**kw)
        self.sa, self.sv0 = sigma_acel, sigma_v0
        self.smr, self.smm = sigma_med_rel, sigma_med_min
        # teto do desvio entre a detecção e a posição prevista, em lados de caixa: sem ele, a incerteza de uma
        # trilha sem detecção cresce tanto que ela captura o item seguinte (junção de itens, vista nos vídeos reais)
        self.desvio_max_rel = desvio_max_rel
        self.peso_tam = peso_tamanho
        self.usar_deriva = usar_deriva
        self.t_ant: float | None = None
        self._vel_recentes: list[tuple[float, np.ndarray]] = []

    # deriva estimada das trilhas confirmadas dos últimos 60 s
    def deriva_interna(self, t) -> np.ndarray:
        self._vel_recentes = [(tt, v) for tt, v in self._vel_recentes if t - tt <= 60]
        if len(self._vel_recentes) < 3:
            return np.zeros(2)
        return np.median(np.array([v for _, v in self._vel_recentes]), 0)

    def _prever(self, tr: Trilha, dt: float):
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        q = self.sa ** 2
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        tr.x = F @ tr.x
        tr.P = F @ tr.P @ F.T + G @ G.T * q

    def _R(self, tam):
        s = max(self.smm, self.smr * tam)
        return np.eye(2) * s * s

    def _iniciar(self, tr: Trilha, det, v0):
        c = _centros(det[None])[0]
        tr.x = np.array([c[0], c[1], v0[0], v0[1]], float)
        s = max(self.smm, self.smr * _tam(det[None])[0])
        tr.P = np.diag([s * s, s * s, self.sv0 ** 2, self.sv0 ** 2])

    def _corrigir(self, tr: Trilha, det):
        z = _centros(det[None])[0]
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        S = H @ tr.P @ H.T + self._R(_tam(det[None])[0])
        K = tr.P @ H.T @ np.linalg.inv(S)
        tr.x = tr.x + K @ (z - H @ tr.x)
        tr.P = (np.eye(4) - K @ H) @ tr.P

    def _custos(self, trilhas, dets):
        C = np.full((len(trilhas), len(dets)), np.inf)
        if not len(trilhas) or not len(dets):
            return C
        cz, tz = _centros(dets), _tam(dets)
        for i, tr in enumerate(trilhas):
            S = tr.P[:2, :2] + self._R(tr.tamanho())
            Si = np.linalg.inv(S)
            d = cz - tr.x[:2]
            m2 = np.einsum("ni,ij,nj->n", d, Si, d)
            lt = np.log(tz / tr.tamanho())
            custo = m2 + self.peso_tam * (lt / 0.5) ** 2
            ok = m2 <= CHI2_2_99 * 2.0
            if self.desvio_max_rel is not None:
                ok &= np.linalg.norm(d, axis=1) <= self.desvio_max_rel * max(tr.tamanho(), 20.0)
            C[i] = np.where(ok, custo, np.inf)
        return C

    def _associar(self, trilhas, dets):
        C = self._custos(trilhas, dets)
        if not np.isfinite(C).any():
            return [], list(range(len(trilhas))), list(range(len(dets)))
        Cf = np.where(np.isfinite(C), C, 1e9)
        li, co = linear_sum_assignment(Cf)
        pares = [(i, j) for i, j in zip(li, co) if np.isfinite(C[i, j])]
        ti = {i for i, _ in pares}; dj = {j for _, j in pares}
        return pares, [i for i in range(len(trilhas)) if i not in ti], [j for j in range(len(dets)) if j not in dj]

    def atualizar(self, t: float, deteccoes: np.ndarray, deriva: np.ndarray | None = None):
        dt = 0.0 if self.t_ant is None else t - self.t_ant
        self.t_ant = t
        for tr in self.ativas:
            if dt > 0:
                self._prever(tr, dt)
        d = deteccoes if len(deteccoes) else np.zeros((0, 6), np.float32)
        alta = d[d[:, 4] >= self.conf_alta]
        baixa = d[(d[:, 4] >= self.conf_baixa) & (d[:, 4] < self.conf_alta)]
        pares, sobra_t, sobra_d = self._associar(self.ativas, alta)
        for i, j in pares:
            self._atualizar_trilha(self.ativas[i], t, alta[j])
        rest = [self.ativas[i] for i in sobra_t]
        pares2, _, _ = self._associar(rest, baixa)
        for i, j in pares2:
            self._atualizar_trilha(rest[i], t, baixa[j])
        if deriva is None or not self.usar_deriva:
            v0 = self.deriva_interna(t) if self.usar_deriva else np.zeros(2)
        else:
            v0 = np.asarray(deriva, float)
        for j in sobra_d:
            tr = self._nova(t, alta[j])
            self._iniciar(tr, alta[j], v0)
            self.ativas.append(tr)
        self._aposentar(t)

    def _atualizar_trilha(self, tr: Trilha, t, det):
        self._corrigir(tr, det)
        self._registrar(tr, t, det)
        if tr.confirmada:
            self._vel_recentes.append((t, tr.x[2:].copy()))


def iou_matriz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(1e-9, aa[:, None] + ab[None, :] - inter)


class RastreadorIoU(_Base):
    """SORT simplificado: Kalman de velocidade constante sobre o centro e custo 1 − IoU."""

    def __init__(self, iou_min=0.1, **kw):
        super().__init__(**kw)
        self.iou_min = iou_min
        self.kf = RastreadorDeriva(usar_deriva=False)
        self.t_ant = None

    def _caixa_prevista(self, tr):
        w = tr.caixas[-1][2] - tr.caixas[-1][0]; h = tr.caixas[-1][3] - tr.caixas[-1][1]
        return [tr.x[0] - w / 2, tr.x[1] - h / 2, tr.x[0] + w / 2, tr.x[1] + h / 2]

    def atualizar(self, t, deteccoes, deriva=None):
        dt = 0.0 if self.t_ant is None else t - self.t_ant
        self.t_ant = t
        for tr in self.ativas:
            if dt > 0:
                self.kf._prever(tr, dt)
        d = deteccoes[deteccoes[:, 4] >= self.conf_alta] if len(deteccoes) else np.zeros((0, 6))
        prev = np.array([self._caixa_prevista(tr) for tr in self.ativas]).reshape(-1, 4)
        I = iou_matriz(prev, d[:, :4]) if len(d) else np.zeros((len(prev), 0))
        usadas = set()
        if I.size:
            li, co = linear_sum_assignment(-I)
            for i, j in zip(li, co):
                if I[i, j] >= self.iou_min:
                    self.kf._corrigir(self.ativas[i], d[j]); self._registrar(self.ativas[i], t, d[j]); usadas.add(j)
        for j in range(len(d)):
            if j not in usadas:
                tr = self._nova(t, d[j]); self.kf._iniciar(tr, d[j], np.zeros(2)); self.ativas.append(tr)
        self._aposentar(t)


class RastreadorCentroide(_Base):
    """Vizinho mais próximo guloso, raio fixo proporcional ao tamanho, sem modelo de movimento."""

    def __init__(self, raio_rel=2.5, raio_min=30.0, **kw):
        super().__init__(**kw)
        self.raio_rel, self.raio_min = raio_rel, raio_min

    def atualizar(self, t, deteccoes, deriva=None):
        d = deteccoes[deteccoes[:, 4] >= self.conf_alta] if len(deteccoes) else np.zeros((0, 6))
        cz = _centros(d) if len(d) else np.zeros((0, 2))
        livres = set(range(len(d)))
        for tr in sorted(self.ativas, key=lambda z: -len(z.t)):
            if not livres:
                break
            b = np.asarray(tr.caixas[-1]); c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            cand = sorted(livres, key=lambda j: np.hypot(*(cz[j] - c)))
            j = cand[0]
            if np.hypot(*(cz[j] - c)) <= max(self.raio_min, self.raio_rel * tr.tamanho()):
                self._registrar(tr, t, d[j]); livres.discard(j)
        for j in livres:
            self.ativas.append(self._nova(t, d[j]))
        self._aposentar(t)


class RastreadorByteTrack(_Base):
    """ByteTrack do Ultralytics (associação por IoU em dois estágios)."""

    def __init__(self, qps=1.0, **kw):
        super().__init__(**kw)
        from types import SimpleNamespace
        from ultralytics.trackers.byte_tracker import BYTETracker
        # nesta versão do Ultralytics o buffer é contado em quadros processados
        args = SimpleNamespace(track_high_thresh=self.conf_alta, track_low_thresh=self.conf_baixa,
                               new_track_thresh=self.conf_alta, track_buffer=max(1, int(self.idade_max * qps)),
                               match_thresh=0.8, fuse_score=True)
        self.bt = BYTETracker(args)
        self.mapa: dict[int, Trilha] = {}

    def atualizar(self, t, deteccoes, deriva=None):
        d = deteccoes if len(deteccoes) else np.zeros((0, 6), np.float32)
        saida = self.bt.update(_Box(d), None)
        for row in saida:
            # linha = x1, y1, x2, y2, id, conf, cls, idx; idx aponta a detecção associada neste quadro.
            # Registra-se a detecção original (como nos demais rastreadores), não a caixa filtrada.
            tid, idx = int(row[4]), int(row[7])
            if not (0 <= idx < len(d)):
                continue
            tr = self.mapa.get(tid)
            if tr is None:
                tr = Trilha(tid); self.mapa[tid] = tr; self.ativas.append(tr)
            self._registrar(tr, t, d[idx])
        self._aposentar(t)

    def _aposentar(self, t):
        vivas = []
        for tr in self.ativas:
            if t - tr.t_ultimo > self.idade_max:
                if len(tr.t) >= 2:
                    self.terminadas.append(tr)
                self.mapa.pop(tr.id, None)
            else:
                vivas.append(tr)
        self.ativas = vivas


class _Box:
    """Adaptador com a interface de ``ultralytics.engine.results.Boxes`` usada pelo BYTETracker."""

    def __init__(self, d: np.ndarray):
        self.data = d
        self.conf = d[:, 4] if len(d) else np.zeros(0)
        self.cls = d[:, 5] if len(d) else np.zeros(0)
        self.xyxy = d[:, :4] if len(d) else np.zeros((0, 4))
        self.xywh = (np.stack([(d[:, 0] + d[:, 2]) / 2, (d[:, 1] + d[:, 3]) / 2, d[:, 2] - d[:, 0], d[:, 3] - d[:, 1]], 1)
                     if len(d) else np.zeros((0, 4)))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return _Box(self.data[idx])


def _vel_final(tr: dict, n: int = 4, inicio: bool = False):
    """Velocidade (px/s) por regressão linear nos n primeiros/últimos pontos."""
    t, x, y = tr["t"], tr["cx"], tr["cy"]
    sl = slice(0, n) if inicio else slice(-n, None)
    tt, xx, yy = t[sl], x[sl], y[sl]
    if len(tt) < 2 or np.ptp(tt) == 0:
        return np.zeros(2)
    return np.array([np.polyfit(tt, xx, 1)[0], np.polyfit(tt, yy, 1)[0]])


def costurar(trilhas: list[dict], gap_max: float = 20.0, sigma_pos: float = 15.0, sigma_vel: float = 6.0,
             limiar: float = 9.21, min_det: int = 3) -> list[dict]:
    """Liga fragmentos de uma mesma trajetória (pós-processamento offline).

    Para cada par (fim da trilha A, início da trilha B) com 0 < t_B0 − t_Afim
    <= ``gap_max``, extrapola as duas pontas até o instante médio do intervalo
    com as velocidades de saída de A e de entrada de B e calcula a distância
    quadrática normalizada pela incerteza (``sigma_pos`` + ``sigma_vel`` × gap).
    O casamento ótimo (húngaro) sob o limiar une as cadeias. Trilhas finais
    com menos de ``min_det`` detecções são descartadas.
    """
    if not trilhas:
        return []
    n = len(trilhas)
    ini = np.array([tr["t"][0] for tr in trilhas]); fim = np.array([tr["t"][-1] for tr in trilhas])
    vf = [_vel_final(tr) for tr in trilhas]; vi = [_vel_final(tr, inicio=True) for tr in trilhas]
    C = np.full((n, n), np.inf)
    for a in range(n):
        gaps = ini - fim[a]
        for b in np.where((gaps > 0) & (gaps <= gap_max))[0]:
            g = gaps[b]
            pa = np.array([trilhas[a]["cx"][-1], trilhas[a]["cy"][-1]]) + vf[a] * g / 2
            pb = np.array([trilhas[b]["cx"][0], trilhas[b]["cy"][0]]) - vi[b] * g / 2
            s = sigma_pos + sigma_vel * g
            d2 = float(np.sum((pa - pb) ** 2) / s ** 2)
            dv = float(np.sum((vf[a] - vi[b]) ** 2) / (2 * sigma_vel) ** 2)
            if d2 <= limiar:
                C[a, b] = d2 + dv
    prox = {}
    if np.isfinite(C).any():
        li, co = linear_sum_assignment(np.where(np.isfinite(C), C, 1e9))
        prox = {a: b for a, b in zip(li, co) if np.isfinite(C[a, b])}
    tem_ant = set(prox.values())
    saida = []
    for a in range(n):
        if a in tem_ant:
            continue
        cadeia = [a]
        while cadeia[-1] in prox:
            cadeia.append(prox[cadeia[-1]])
        partes = [trilhas[i] for i in cadeia]
        chaves = ["t", "cx", "cy", "w", "h", "conf", "cls"] + (["extra"] if all("extra" in p for p in partes) else [])
        tr = {k: np.concatenate([p[k] for p in partes]) for k in chaves}
        tr["id"] = partes[0]["id"]
        tr["n_fragmentos"] = len(partes)
        if len(tr["t"]) >= min_det:
            saida.append(tr)
    return saida


RASTREADORES = {
    "deriva": RastreadorDeriva,
    "kalman_sem_deriva": lambda **kw: RastreadorDeriva(usar_deriva=False, **kw),
    "iou_sort": RastreadorIoU,
    "centroide": RastreadorCentroide,
    "bytetrack": RastreadorByteTrack,
}
