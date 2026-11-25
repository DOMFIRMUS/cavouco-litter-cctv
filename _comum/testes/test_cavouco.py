"""Testes do pacote cavouco (rodar com:  python -m pytest _comum/testes -q)."""
from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cavouco import contagem, estatistica, inventario, osd, sintetico as si, sol  # noqa: E402
from cavouco.rastreamento import RASTREADORES, costurar, iou_matriz  # noqa: E402


# --- inventário ------------------------------------------------------------
def test_nome_nvr():
    d = inventario._ler_nome("NVR_ch1_main_20240921113508_20240921120000.dav")
    assert d["inicio"] == datetime(2024, 9, 21, 11, 35, 8) and d["fim"] == datetime(2024, 9, 21, 12, 0, 0)
    assert inventario._ler_nome("NVR_ch1_main_20240606203000_20240606210000a.dav")["ext"] == "dav"
    assert inventario._ler_nome("08.00.00-08.30.00[R][0@0][0].dav") is None


def test_deduplicar_prefere_dav():
    df = pd.DataFrame({
        "inicio": pd.to_datetime(["2024-10-01 12:00", "2024-10-01 12:00", "2024-10-01 12:30"]),
        "fim": pd.to_datetime(["2024-10-01 12:30", "2024-10-01 12:30", "2024-10-01 13:00"]),
        "formato_nome": "nvr", "ext": ["mp4", "dav", "dav"], "caminho": ["a.mp4", "a.dav", "b.dav"],
        "bytes": [500, 100, 100]})
    u = inventario.deduplicar(df)
    assert len(u) == 2 and u.iloc[0].ext == "dav" and (u.dur_s == 1800).all()


# --- sol ---------------------------------------------------------------------
@pytest.mark.parametrize("dia", [date(2024, 6, 21), date(2025, 12, 21), date(2026, 3, 20)])
def test_nascer_por_recife(dia):
    na, po = sol.nascer_por(dia)
    # Recife (8° S), hora local: nascer de ~04:59 (dez) a ~05:40 (jun); pôr de ~17:12 (jun) a ~17:35 (dez/mar)
    assert 4 * 60 + 50 <= na.hour * 60 + na.minute <= 5 * 60 + 50
    assert 17 * 60 <= po.hour * 60 + po.minute <= 17 * 60 + 45


# --- OSD ---------------------------------------------------------------------
def test_osd_texto_e_restricoes():
    assert osd.texto(datetime(2024, 9, 21, 13, 59, 59)) == "21092024135959"
    assert len(osd.X_CELULAS) == 14 and len(osd.PERMITIDOS) == 14


# --- contagem ----------------------------------------------------------------
def test_distancia_assinada_sentido():
    linha = [(960, 0), (960, 1080)]
    s = contagem.distancia_assinada(np.array([900, 1000]), np.array([500, 500]), linha, np.array([1.0, 0.0]))
    assert s[0] < 0 < s[1]


def _trilha(xs, ys, t0=0.0, cls=1):
    n = len(xs)
    return {"id": 1, "t": t0 + np.arange(n, dtype=float), "cx": np.asarray(xs, float), "cy": np.asarray(ys, float),
            "w": np.full(n, 40.0), "h": np.full(n, 30.0), "conf": np.full(n, 0.8), "cls": np.full(n, cls)}


def test_resumir_conta_cruzamento_e_saldo():
    geom = {"agua": None, "linha": [(960, 0), (960, 1080)], "jusante": [1, 0]}
    ida = _trilha(np.linspace(800, 1100, 10), np.full(10, 500))
    volta = _trilha(np.r_[np.linspace(800, 1100, 6), np.linspace(1100, 800, 6)], np.full(12, 500))
    df = contagem.resumir([ida, volta], geom)
    assert list(df.cruzamento) == [1, 0]              # a que cruzou e voltou tem saldo nulo
    assert df.vel_eixo.iloc[0] == pytest.approx(300 / 9, rel=1e-6)


# --- rastreamento ------------------------------------------------------------
def test_iou():
    a = np.array([[0, 0, 10, 10]], float); b = np.array([[5, 5, 15, 15], [20, 20, 30, 30]], float)
    I = iou_matriz(a, b)
    assert I[0, 0] == pytest.approx(25 / 175) and I[0, 1] == 0


@pytest.mark.parametrize("nome", ["deriva", "kalman_sem_deriva", "centroide", "iou_sort"])
def test_rastreador_um_objeto(nome):
    """Um objeto em movimento retilíneo lento gera uma trilha única."""
    rt = RASTREADORES[nome]()
    for t in range(20):
        x = 100 + 5 * t
        rt.atualizar(float(t), np.array([[x - 20, 480, x + 20, 520, 0.9, 1]], np.float32))
    trs = rt.finalizar()
    assert len(trs) == 1 and len(trs[0]["t"]) == 20


def test_deriva_supera_iou_em_baixa_taxa():
    """A 5 s entre quadros, o rastreador por Mahalanobis recupera mais cruzamentos que o SORT por IoU."""
    c = si.Cenario(duracao_s=900, taxa_chegada=1 / 30, fp_por_quadro=0.0, revocacao=0.95)
    ver = si.gerar(c, semente=3)
    v = np.array(c.vel_media); jus = v / np.linalg.norm(v)
    cen = np.array([960, 540]); p = np.array([-jus[1], jus[0]]) * 2000
    geom = {"agua": None, "linha": [(cen - p).tolist(), (cen + p).tolist()], "jusante": jus.tolist()}
    ev = si.cruzamentos_verdadeiros(ver, geom["linha"], jus, c.duracao_s)
    obs = si.observar(ver, c, 5.0, semente=4)
    rev = {}
    for nome in ("deriva", "iou_sort"):
        rt = RASTREADORES[nome](idade_max=15.0)
        for t, a in obs:
            rt.atualizar(t, a[:, :6])
        trs = costurar(rt.finalizar(min_det=2), gap_max=30)
        rev[nome] = si.avaliar_contagem(contagem.resumir(trs, geom), ev, janela_s=20)["revocacao"]
    assert rev["deriva"] > rev["iou_sort"] + 0.3


def test_costura_une_fragmentos():
    a = _trilha(np.linspace(100, 300, 5), np.full(5, 500.0), t0=0)
    b = _trilha(np.linspace(400, 600, 5), np.full(5, 500.0), t0=7)
    b["id"] = 2
    out = costurar([a, b], gap_max=10, sigma_pos=15, sigma_vel=6)
    assert len(out) == 1 and len(out[0]["t"]) == 10 and out[0]["n_fragmentos"] == 2


# --- estatística -------------------------------------------------------------
def test_eventos_chuva():
    idx = pd.date_range("2024-05-01", periods=48, freq="h")
    s = pd.Series(0.0, index=idx)
    s.iloc[5:8] = [2.0, 5.0, 1.0]          # evento 1: 8 mm
    s.iloc[30:31] = [1.0]                  # abaixo do total mínimo
    ev = estatistica.eventos_chuva(s, total_min=5.0)
    assert len(ev) == 1 and ev.total_mm.iloc[0] == pytest.approx(8.0) and ev.pico_mm_h.iloc[0] == 5.0


def test_indice_histerese_sinal():
    t = np.linspace(0, np.pi, 40)
    controle = np.sin(t)
    adiantada = np.sin(t + 0.6).clip(0)     # resposta que sobe antes do controle: laço horário
    assert estatistica.indice_histerese(controle, adiantada) > 0


def test_curva_mv_primeira_lavagem():
    chuva = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    cedo = np.array([8.0, 1.0, 1.0, 0.0, 0.0, 0.0])     # itens chegam no começo da chuva
    tarde = np.array([0.0, 0.0, 1.0, 1.0, 4.0, 4.0])    # itens chegam depois da chuva
    a, b = estatistica.curva_mv(chuva, cedo), estatistica.curva_mv(chuva, tarde)
    assert a["b"] < 1 < b["b"]
    assert a["ff30"] > 0.3 > b["ff30"]
    assert a["defasagem_centroide_h"] < 0 < b["defasagem_centroide_h"]
    assert np.isnan(estatistica.curva_mv(np.zeros(5), cedo[:5])["b"])
