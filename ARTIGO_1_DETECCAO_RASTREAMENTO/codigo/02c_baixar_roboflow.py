"""Baixa bases públicas de lixo flutuante do Roboflow Universe (formato YOLOv8) para o pré-treino (Artigo 1).

A chave de API vem de cavouco.credenciais (arquivo privado no perfil do usuário) e não é gravada nem impressa.
Cada base vai para TRABALHO/dados_externos/roboflow/<projeto>_v<versão>/, com MANIFESTO.json (origem, licença,
classes e contagens) para a atribuição exigida pela licença CC BY 4.0.

Uso:  python 02c_baixar_roboflow.py
"""
from __future__ import annotations

import json
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, util  # noqa: E402
from cavouco.credenciais import chave_roboflow  # noqa: E402

DESTINO = config.TRABALHO / "dados_externos" / "roboflow"
BASES = [  # (workspace, projeto, versão): lixo flutuante sobre água, caixas, CC BY 4.0
    ("flow-g9yqk", "flow_img_train", 2),                          # cópia do FloW-Img (garrafas, águas interiores)
    ("kyriaki-kylili-wwang", "floating-litter-detection", 4),     # garrafas, plástico rígido/mole, isopor, máscaras
    ("floatinggarbage", "floating_garbage-detection", 7),         # garrafas, tampas, cortiça, máscaras, polietileno
]


def _json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)


def baixar(ws: str, pj: str, v: int, chave: str):
    pasta = DESTINO / f"{pj}_v{v}"
    if (pasta / "MANIFESTO.json").exists():
        print(f"[pula] {pj} v{v} já baixado", flush=True)
        return
    info = _json(f"https://api.roboflow.com/{ws}/{pj}?api_key={chave}")["project"]
    url = f"https://api.roboflow.com/{ws}/{pj}/{v}/yolov8?api_key={chave}"
    for _ in range(30):                     # a exportação pode estar sendo gerada no servidor
        d = _json(url)
        link = (d.get("export") or {}).get("link")
        if link:
            break
        time.sleep(10)
    else:
        print(f"[falha] {pj} v{v}: exportação indisponível", flush=True)
        return
    pasta.mkdir(parents=True, exist_ok=True)
    zipf = pasta / "dados.zip"
    with urllib.request.urlopen(link, timeout=600) as r, open(zipf, "wb") as fh:
        shutil.copyfileobj(r, fh)
    with zipfile.ZipFile(zipf) as z:
        z.extractall(pasta / "extraido")
    zipf.unlink()
    contagem = {s: len(list((pasta / "extraido" / s / "images").glob("*"))) for s in ("train", "valid", "test")}
    util.salvar_json({"workspace": ws, "projeto": pj, "versao": v, "nome": info.get("name"), "licenca": info.get("license"),
                      "classes": list((info.get("classes") or {}).keys()),
                      "url": f"https://universe.roboflow.com/{ws}/{pj}/dataset/{v}", "imagens": contagem,
                      "baixado_em": time.strftime("%Y-%m-%d")}, pasta / "MANIFESTO.json")
    print(f"[ok] {pj} v{v}: {contagem}", flush=True)


def main():
    chave = chave_roboflow()
    if not chave:
        sys.exit("sem chave do Roboflow (ver cavouco/credenciais.py)")
    DESTINO.mkdir(parents=True, exist_ok=True)
    for ws, pj, v in BASES:
        try:
            baixar(ws, pj, v, chave)
        except Exception as e:          # mensagem sem a URL, que contém a chave
            print(f"[erro] {pj} v{v}: {type(e).__name__}", flush=True)


if __name__ == "__main__":
    main()
