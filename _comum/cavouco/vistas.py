"""Enquadramentos (vistas) da câmera PTZ ao longo do acervo.

A câmera é uma speed dome: zoom e direção mudaram várias vezes entre 2024 e
2026 e há trocas de preset dentro do dia (ex.: vista aberta às quartas-feiras
em jun–jul/2024). Descritores de aparência global e correspondência de pontos
ORB falharam aqui, porque a textura da água (reflexos, sombra das árvores,
ondulação) domina a imagem e muda ao longo do dia. A solução adotada tem duas
camadas:

1. **Períodos curados** (``DADOS/vistas/periodos_vistas.yaml``), definidos por
   inspeção visual de pranchas com uma miniatura por dia;
2. **Verificação por gravação**: embedding da miniatura do primeiro quadro
   (rede YOLO11n pré-treinada no COCO, vetor das camadas profundas, robusto a
   iluminação) comparado, por similaridade de cosseno, com o embedding médio
   de cada vista. A gravação recebe a vista do seu período se essa for a mais
   parecida e a similaridade passar do limiar; senão vira vista 0 ("outra",
   excluída das séries). Gravações noturnas/IR herdam a vista do período.

Uso:  python -m cavouco.vistas
Saídas: DADOS/vistas/vistas.csv, vistas_resumo.csv, vista_NN.jpg e outras_*.jpg
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from . import config, util

PERIODOS = config.DADOS / "vistas" / "periodos_vistas.yaml"


def carregar_periodos() -> dict:
    """Vistas com período próprio (desde/ate) e presets alternativos (dentro_de + sementes)."""
    d = yaml.safe_load(PERIODOS.read_text(encoding="utf-8"))["vistas"]
    out = {}
    for k, v in d.items():
        v = dict(v)
        if "desde" in v:
            v["desde"] = pd.Timestamp(v["desde"]); v["ate"] = pd.Timestamp(v["ate"]) + pd.Timedelta(days=1)
        v["sementes"] = [str(s) for s in v.get("sementes", [])]
        out[int(k)] = v
    return out


def vista_do_periodo(t: pd.Timestamp, periodos: dict) -> int:
    for k, p in periodos.items():
        if "desde" in p and p["desde"] <= t < p["ate"]:
            return k
    return 0


def embeddings(minis: dict, ids, lote: int = 32) -> np.ndarray:
    """Embeddings (normalizados) das miniaturas com o YOLO11n do COCO."""
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    m = YOLO(str(config.TRABALHO / "modelos_base" / "yolo11n.pt"))
    out = []
    for i in range(0, len(ids), lote):
        imgs = [cv2.imdecode(np.asarray(minis[j]), cv2.IMREAD_COLOR) for j in ids[i:i + lote]]
        for img in imgs:                       # apaga as legendas (nome e data/hora)
            img[0:22, 0:130] = 0; img[245:270, 330:480] = 0
        e = m.embed(imgs, imgsz=320, verbose=False)
        out += [x.cpu().numpy().ravel() for x in e]
        if i % 1600 == 0:
            print(f"  embeddings {i}/{len(ids)}", flush=True)
    E = np.array(out, np.float32)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--limiar", type=float, default=0.80, help="similaridade mínima com a vista do período")
    a = ap.parse_args(argv)
    util.baixar_prioridade()
    out = config.DADOS / "vistas"
    periodos = carregar_periodos()
    inv = pd.read_csv(config.DADOS / "inventario" / "inventario.csv", parse_dates=["inicio", "fim"])
    z = np.load(config.TRABALHO / "vistas_primeiros_quadros.npz", allow_pickle=True)
    sat = dict(zip(z["ids"], z["sat"])); minis = z["minis"].item()
    df = inv[["id", "inicio"]].copy().sort_values("inicio").reset_index(drop=True)
    df["saturacao"] = df.id.map(sat)
    df["ir"] = df.saturacao.isna() | (df.saturacao < 8)
    df["vista_periodo"] = [vista_do_periodo(t, periodos) for t in df.inicio]
    dia = (~df.ir) & df.id.isin(minis.keys())
    cache = config.TRABALHO / "vistas_embeddings.npz"
    ids_dia = df.id[dia].tolist()
    if cache.exists() and list(np.load(cache, allow_pickle=True)["ids"]) == ids_dia:
        E = np.load(cache, allow_pickle=True)["E"]
    else:
        E = embeddings(minis, ids_dia)
        np.savez_compressed(cache, ids=np.array(ids_dia), E=E)
    vp = df.vista_periodo[dia].to_numpy()

    def media_robusta(Ev):
        m = Ev.mean(0); m /= np.linalg.norm(m)
        s = Ev @ m
        Ev = Ev[s >= np.quantile(s, 0.2)] if len(Ev) >= 5 else Ev   # descarta os 20 % mais distantes
        m = Ev.mean(0); return m / np.linalg.norm(m)

    # referência de cada vista: média robusta das gravações do período; presets alternativos
    # (dentro_de) partem das sementes e são refinados uma vez com as gravações atribuídas a eles
    ids_arr = np.array(ids_dia)
    ref = {v: media_robusta(E[vp == v]) for v in periodos if "desde" in periodos[v] and (vp == v).any()}
    alternativas = {v: p for v, p in periodos.items() if "dentro_de" in p}
    for v, p in alternativas.items():
        sem = np.isin(ids_arr, p["sementes"])
        if sem.any():
            ref[v] = media_robusta(E[sem])
    permitidas = {v: [v] + [w for w, p in alternativas.items() if p["dentro_de"] == v] for v in periodos if "desde" in periodos[v]}

    def atribuir():
        vis, sim = np.zeros(len(vp), int), np.full(len(vp), np.nan)
        for i, v in enumerate(vp):
            cand = [w for w in permitidas.get(v, []) if w in ref]
            if not cand:
                continue
            s = [float(E[i] @ ref[w]) for w in cand]
            j = int(np.argmax(s)); vis[i], sim[i] = cand[j], s[j]
        return vis, sim
    vista, sim_periodo = atribuir()
    for v in alternativas:                         # refinamento das referências alternativas
        if (vista == v).sum() >= 3:
            ref[v] = media_robusta(E[vista == v])
    vista, sim_periodo = atribuir()
    vista = np.where(sim_periodo >= a.limiar, vista, 0)  # quadro ilegível (escuro, lente molhada)
    chaves = sorted(ref)
    S = E @ np.stack([ref[v] for v in chaves]).T
    df.loc[dia, "sim_vista"] = sim_periodo
    df.loc[dia, "vista_mais_parecida"] = np.array(chaves)[S.argmax(1)]
    df["vista"] = df.vista_periodo
    df.loc[dia, "vista"] = vista
    df["vista_por_periodo"] = ~dia
    df.to_csv(out / "vistas.csv", index=False)
    resumo = df.groupby("vista").agg(n=("id", "size"), diurnas=("ir", lambda s: int((~s).sum())),
                                     ini=("inicio", "min"), fim=("inicio", "max"))
    resumo["nome"] = [periodos.get(v, {}).get("nome", "outra/sem período") for v in resumo.index]
    resumo.to_csv(out / "vistas_resumo.csv")
    print(resumo.to_string())
    # pranchas de conferência: representantes de cada vista e as gravações reclassificadas como "outra"
    for v in chaves:
        idx = np.where(vista == v)[0]
        if len(idx):
            j = idx[np.argmax(S[idx, chaves.index(v)])]
            cv2.imwrite(str(out / f"vista_{v:02d}.jpg"), cv2.imdecode(np.asarray(minis[ids_dia[j]]), cv2.IMREAD_COLOR))
    # conferência visual: gravações atribuídas a presets alternativos ou descartadas (vista 0)
    outras = np.where(np.isin(vista, [0] + list(alternativas)))[0]
    for f in out.glob("outras_*.jpg"):
        f.unlink()
    for p in range(0, min(len(outras), 400), 80):
        tela = np.zeros((8 * 135, 10 * 240, 3), np.uint8)
        for i, j in enumerate(outras[p:p + 80]):
            img = cv2.resize(cv2.imdecode(np.asarray(minis[ids_dia[j]]), cv2.IMREAD_COLOR), (240, 135))
            cv2.putText(img, f"{ids_dia[j][:12]} p{vp[j]} v{vista[j]} {sim_periodo[j]:.3f}", (2, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
            y, x = divmod(i, 10)
            tela[y * 135:(y + 1) * 135, x * 240:(x + 1) * 240] = img
        cv2.imwrite(str(out / f"outras_{p // 80 + 1:02d}.jpg"), tela, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f"diurnas em presets alternativos ou descartadas: {len(outras)} de {int(dia.sum())}")


if __name__ == "__main__":
    main()
