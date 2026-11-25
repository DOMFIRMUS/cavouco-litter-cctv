"""Descreve o conjunto anotado (Artigo 1): tabela por divisão e classe, tamanhos e vazamento.

- Tabela: imagens, imagens sem rótulo, instâncias por classe e vídeos de
  origem em cada subconjunto das divisões por vídeo, temporal e original.
- Tamanho das caixas (lado geométrico no quadro 1920x1080) por classe.
- Vazamento da divisão original (por quadro): fração das imagens de
  validação/teste com uma imagem de treino do MESMO vídeo a até 5 s (pelo
  horário lido na legenda).
- Figura: histogramas de tamanho por classe e linha do tempo das imagens.

Saídas: saidas/tabelas/dataset_*.csv, saidas/dataset_resumo.json e
saidas/figuras/figS_dataset.(pdf|png).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, estilo, util  # noqa: E402

SAIDAS = config.ARTIGO1 / "saidas"
CLASSES = ["non-plastic", "plastic", "unidentified"]


def caixas(meta: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for r in meta.itertuples():
        p = Path(config.no_disco_atual(r.rotulo))       # caminhos gravados com a letra antiga do disco de dados
        if not p.exists():
            continue
        for ln in p.read_text().split("\n"):
            v = ln.split()
            if len(v) >= 5:
                c, x, y, w, h = int(v[0]), *map(float, v[1:5])
                linhas.append({"img640": r.img640, "classe": CLASSES[c], "lado_px": np.sqrt(w * 1920 * h * 1080),
                               "larg_px": w * 1920, "alt_px": h * 1080})
    return pd.DataFrame(linhas)


def vazamento(meta: pd.DataFrame, janela_s: int = 5) -> dict:
    m = meta.dropna(subset=["osd"]).copy()
    m["osd"] = pd.to_datetime(m.osd)
    tr = m[m.split_roboflow == "train"]
    out = {}
    for s in ("valid", "test"):
        q = m[m.split_roboflow == s]
        viz = 0
        for r in q.itertuples():
            mesmos = tr[tr.video == r.video]
            if len(mesmos) and (abs((mesmos.osd - r.osd).dt.total_seconds()) <= janela_s).any():
                viz += 1
        out[s] = viz / max(1, len(q))
    return out


def main():
    estilo.configurar()
    import matplotlib.pyplot as plt
    meta = pd.read_csv(config.DADOS / "anotacoes" / "proshea_metadados.csv", parse_dates=["osd"])
    cx = caixas(meta).merge(meta[["img640", "split_video", "split_temporal", "split_roboflow", "video"]], on="img640")
    tabs = []
    for col in ("split_video", "split_temporal", "split_roboflow"):
        g = meta.groupby(col).agg(imagens=("img640", "size"), sem_rotulo=("n_inst", lambda s: int((s == 0).sum())),
                                  videos=("video", "nunique"))
        inst = cx.groupby([col, "classe"]).size().unstack(fill_value=0)
        t = g.join(inst).reset_index().rename(columns={col: "subconjunto"})
        t.insert(0, "divisao", col.replace("split_", ""))
        tabs.append(t)
    tab = pd.concat(tabs, ignore_index=True)
    tam = cx.groupby("classe").lado_px.describe(percentiles=[0.1, 0.5, 0.9]).round(1)
    tam["frac_menor_32px"] = cx.groupby("classe").lado_px.apply(lambda s: float((s < 32).mean())).round(3)
    vaz = vazamento(meta)
    (SAIDAS / "tabelas").mkdir(parents=True, exist_ok=True)
    tab.to_csv(SAIDAS / "tabelas" / "dataset_divisoes.csv", index=False)
    tam.to_csv(SAIDAS / "tabelas" / "dataset_tamanhos.csv")
    resumo = {"n_imagens": int(len(meta)), "n_instancias": int(len(cx)), "n_videos": int(meta.video.nunique()),
              "originais_recuperados": int(meta.original.notna().sum()),
              "frac_originais": float(meta.original.notna().mean()),
              "periodo": [str(meta.osd.min()), str(meta.osd.max())],
              "instancias_por_classe": cx.classe.value_counts().to_dict(),
              "lado_mediano_px": cx.groupby("classe").lado_px.median().round(1).to_dict(),
              "vazamento_roboflow_5s": vaz}
    util.salvar_json(resumo, SAIDAS / "dataset_resumo.json")
    print(tab.to_string()); print(tam.to_string()); print(resumo)

    fig, ax = plt.subplots(1, 2, figsize=(estilo.LARGURA["toda"], 55 * estilo.MM),
                           gridspec_kw={"width_ratios": [1, 1.4]})
    bins = np.logspace(np.log10(10), np.log10(400), 30)
    for c in CLASSES:
        ax[0].hist(cx[cx.classe == c].lado_px, bins=bins, histtype="step", lw=1.2, color=estilo.COR_CLASSE[c], label=c)
    ax[0].set_xscale("log"); ax[0].set_xlabel("Box size, √(w·h) in 1920×1080 frame (px)"); ax[0].set_ylabel("Instances")
    ax[0].axvline(32, color=estilo.APAGADO, lw=0.6, ls="--"); ax[0].legend()
    estilo.rotulo_painel(ax[0], "a")
    d = meta.dropna(subset=["osd"]).copy()
    d["dia"] = pd.to_datetime(d.osd).dt.floor("D")
    cores = {"train": estilo.SERIES[0], "val": estilo.SERIES[1], "test": estilo.SERIES[2]}
    for s, g in d.groupby("split_video"):
        n = g.groupby("dia").size()
        ax[1].bar(n.index, n.values, width=1.0, color=cores.get(s, estilo.APAGADO), label=s, alpha=0.9)
    ax[1].set_ylabel("Annotated images per day"); ax[1].legend(title="video-level split")
    estilo.rotulo_painel(ax[1], "b")
    fig.autofmt_xdate()
    estilo.salvar(fig, SAIDAS / "figuras" / "figS_dataset")


if __name__ == "__main__":
    main()
