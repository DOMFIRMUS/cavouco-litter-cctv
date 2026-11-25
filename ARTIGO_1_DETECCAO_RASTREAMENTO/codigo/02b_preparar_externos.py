"""Prepara o conjunto "externo" para o pré-treino do detector (Artigo 1).

Fontes, ambas com licença CC BY 4.0 (atribuição em ATRIBUICAO.txt, gerado junto):
1. Floating Waste and Aquatic Vegetation Image Dataset from Turbid Rivers (Radam et al., Mendeley Data, versão 2,
   doi:10.17632/j26w4m645z.2): 1.577 imagens de rios túrbidos de Banjarmasin (Indonésia), parte quadros de vídeo a
   ~1 qps, classes lixo flutuante e vegetação do rio, divisão por vídeo de origem (70/20/10);
2. garbage-kgarg v1 (vitoria-rocha, Roboflow Universe, projeto PROSHEA): imagens sintéticas de recortes de objetos
   colados sobre quadros da câmera do Cavouco, classes não plástico e plástico; entra uma amostra (o conjunto
   repete 64 recortes sobre 6 fundos e não deve dominar o pré-treino).

Classes do conjunto externo: 0 lixo, 1 vegetação (lixo flutuante e os dois tipos sintéticos viram "lixo"). As
imagens são copiadas para TRABALHO/dataset_proshea/externo/{train,val,test}/{images,labels}; o teste é só o da
base de rios túrbidos.

Uso:  python 02b_preparar_externos.py [--sintetico-treino 1500] [--sintetico-val 300]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config  # noqa: E402

TURBIDO = config.TRABALHO / "dados_externos" / "turbid_rivers" / "extraido" / "Floating Waste and River Vegetation Dataset"
SINTETICO = Path(rf"{config.DISCO_DADOS}\Coding\yolov7")                      # exportação Roboflow garbage-kgarg v1 (PROSHEA)
ROBOFLOW = config.TRABALHO / "dados_externos" / "roboflow"   # bases do Universe (02c_baixar_roboflow.py)
TETO_ROBOFLOW = {"train": 2500, "val": 500}                 # por base, para o pré-treino caber no tempo de CPU
DEST = config.TRABALHO / "dataset_proshea" / "externo"


def copiar(img: Path, lbl: Path, destino: Path, prefixo: str, mapa: dict[int, int]) -> int:
    """Copia uma imagem e o rótulo remapeado; devolve o número de caixas."""
    linhas = []
    if lbl.exists():
        for ln in lbl.read_text().splitlines():
            c = ln.split()
            if len(c) >= 5 and int(float(c[0])) in mapa:
                linhas.append(" ".join([str(mapa[int(float(c[0]))])] + c[1:5]))
    nome = f"{prefixo}_{img.stem}"
    shutil.copy2(img, destino / "images" / f"{nome}{img.suffix.lower()}")
    (destino / "labels" / f"{nome}.txt").write_text("\n".join(linhas) + ("\n" if linhas else ""), encoding="utf-8")
    return len(linhas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sintetico-treino", type=int, default=1500)
    ap.add_argument("--sintetico-val", type=int, default=300)
    a = ap.parse_args()
    if DEST.exists():
        shutil.rmtree(DEST)
    contagem = {}
    for sub in ("train", "val", "test"):
        d = DEST / sub
        (d / "images").mkdir(parents=True); (d / "labels").mkdir(parents=True)
        n_img = n_box = 0
        # 1) rios túrbidos: 0 floating_waste -> 0 lixo, 1 river_vegetation -> 1 vegetação
        for img in sorted((TURBIDO / sub / "images").glob("*.*")):
            n_box += copiar(img, TURBIDO / sub / "labels" / f"{img.stem}.txt", d, "turbido", {0: 0, 1: 1})
            n_img += 1
        # 2) amostra do sintético do PROSHEA (só treino e validação): 0 non-plastic e 1 plastic -> 0 lixo
        n_sint = {"train": a.sintetico_treino, "val": a.sintetico_val}.get(sub, 0)
        pasta_s = SINTETICO / ("train" if sub == "train" else "valid")
        if n_sint and pasta_s.exists():
            imgs = sorted((pasta_s / "images").glob("*.*"))
            rng = np.random.default_rng(config.SEMENTE)
            for img in [imgs[i] for i in sorted(rng.choice(len(imgs), min(n_sint, len(imgs)), replace=False))]:
                n_box += copiar(img, pasta_s / "labels" / f"{img.stem}.txt", d, "sintetico", {0: 0, 1: 0})
                n_img += 1
        # 3) bases do Roboflow Universe (todas as classes -> 0 lixo), só treino e validação
        for base in sorted(p for p in ROBOFLOW.glob("*") if (p / "MANIFESTO.json").exists()) if sub != "test" else []:
            pasta_r = base / "extraido" / ("train" if sub == "train" else "valid")
            imgs = sorted((pasta_r / "images").glob("*.*"))
            if not imgs:
                continue
            rng = np.random.default_rng(config.SEMENTE)
            sel = sorted(rng.choice(len(imgs), min(TETO_ROBOFLOW[sub], len(imgs)), replace=False))
            for img in [imgs[i] for i in sel]:
                n_box += copiar(img, pasta_r / "labels" / f"{img.stem}.txt", d, f"rf_{base.name}", {c: 0 for c in range(50)})
                n_img += 1
        contagem[sub] = (n_img, n_box)
    (DEST / "data.yaml").write_text(
        "train: train/images\nval: val/images\ntest: test/images\nnc: 2\n"   # caminhos relativos ao data.yaml
        "names: ['litter', 'vegetation']\n", encoding="utf-8")
    manifestos = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(ROBOFLOW.glob("*/MANIFESTO.json"))]
    texto_rf = "".join(
        f"{i}. {m['nome']} ({m['workspace']}/{m['projeto']}, versão {m['versao']}). Roboflow Universe, {m['url']}. "
        f"Licença {m['licenca']}. Alterações: amostra de até {TETO_ROBOFLOW['train']} imagens de treino e "
        f"{TETO_ROBOFLOW['val']} de validação, classes ({', '.join(m['classes'])}) unidas em 'lixo', prefixo 'rf_'.\n"
        for i, m in enumerate(manifestos, start=3))
    (DEST / "ATRIBUICAO.txt").write_text(
        "Conjunto externo do pré-treino (projeto 09, Artigo 1), montado por 02b_preparar_externos.py.\n\n"
        "1. Radam, I.F. et al. Floating Waste and Aquatic Vegetation Image Dataset from Turbid Rivers. Mendeley Data, "
        "v2, 2026. doi:10.17632/j26w4m645z.2. Licença CC BY 4.0. Alterações: classes renomeadas (lixo, vegetação) "
        "e arquivos renomeados com o prefixo 'turbido_'.\n"
        "2. vitoria-rocha. garbage-kgarg, versão 1. Roboflow Universe, 2024. "
        "https://universe.roboflow.com/vitoria-rocha/garbage-kgarg. Licença CC BY 4.0. Alterações: amostra aleatória, "
        "classes 'non-plastic' e 'plastic' unidas em 'lixo', prefixo 'sintetico_'.\n" + texto_rf, encoding="utf-8")
    for sub, (ni, nb) in contagem.items():
        print(f"{sub}: {ni} imagens, {nb} caixas")


if __name__ == "__main__":
    main()
