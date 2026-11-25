"""Confere de que gravações vêm os fundos das imagens sintéticas do PROSHEA usadas no pré-treino (Artigo 1).

As imagens sintéticas (garbage-kgarg, Roboflow Universe) colam itens de lixo recortados sobre quadros desta câmera,
que guardam a legenda de data e hora. Se o fundo vier de uma gravação dos vídeos de teste ou validação da divisão
por vídeo, o modelo pré-treinado viu o fundo dessas cenas (não os itens anotados), um vazamento parcial que precisa
ser relatado. O script lê a legenda de cada imagem sintética do conjunto externo (mesmo leitor de
01_preparar_dataset.py), localiza a gravação no inventário e cruza com a divisão por vídeo das anotações.

Saídas: saidas/tabelas/sinteticos_origem.csv (uma linha por imagem) e saidas/sinteticos_origem.json (resumo).
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, util  # noqa: E402

EXTERNO = config.TRABALHO / "dataset_proshea" / "externo"
# os seis quadros usados como fundo, conferidos à vista nas legendas em 01/11/2026 (a leitura automática erra quando
# um item colado cobre dígitos) e a divisão por vídeo da gravação de cada um
FUNDOS_A_VISTA = {"2024-06-18 15:48:51": "20240618153000_20240618160000 (treino)",
                  "2024-06-22 06:24:24": "20240622060000_20240622063000 (teste; 24 quadros, nenhum item anotado)",
                  "2024-07-05 10:56:51": "20240705103000_20240705110000 (treino)",
                  "2024-07-05 16:10:47": "20240705160000_20240705163000 (validação; 12 quadros, nenhum item anotado)",
                  "2024-07-10 10:57:21": "20240710103001_20240710110000 (treino)",
                  "2024-07-24 11:37:28": "20240724113000_20240724120000 (treino)"}
SAIDAS = config.ARTIGO1 / "saidas"


def main():
    util.baixar_prioridade()
    leitor = pickle.loads((config.TRABALHO / "leitor_osd_640_2024.pkl").read_bytes())
    inv = pd.read_csv(config.DADOS / "inventario" / "inventario.csv", parse_dates=["inicio", "fim"])
    inv = inv.sort_values("inicio").reset_index(drop=True)
    meta = pd.read_csv(config.DADOS / "anotacoes" / "proshea_metadados.csv")
    meta["id"] = meta.arquivo.astype(str).str.extract(r"(\d{14}_\d{14})")[0]
    divisao_id = meta.dropna(subset=["id"]).groupby("id").split_video.first().to_dict()
    meta["dia"] = pd.to_datetime(meta.osd, errors="coerce").dt.normalize()
    dias_teste = set(meta[meta.split_video == "test"].dia.dropna())
    linhas = []
    for sub in ("train", "val"):
        for p in sorted((EXTERNO / sub / "images").glob("sintetico_*")):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            dt, conf, _ = leitor.ler(cv2.imread(str(p)), ano="2024")
            rid = None
            if dt is not None:
                j = np.searchsorted(inv.inicio.values, np.datetime64(dt), side="right") - 1
                if j >= 0 and inv.fim.values[j] > np.datetime64(dt):
                    rid = inv.id.iat[j]
            linhas.append({"imagem": p.name, "subconjunto": sub, "osd": dt, "osd_conf": conf, "gravacao": rid,
                           "divisao_da_gravacao": divisao_id.get(rid, "fora do conjunto anotado") if rid else None,
                           "mesmo_dia_de_video_de_teste": bool(dt is not None and pd.Timestamp(dt).normalize() in dias_teste)})
    df = pd.DataFrame(linhas)
    (SAIDAS / "tabelas").mkdir(parents=True, exist_ok=True)
    df.to_csv(SAIDAS / "tabelas" / "sinteticos_origem.csv", index=False)
    lidas = df[df.gravacao.notna()]
    resumo = {"imagens": int(len(df)), "com_gravacao_identificada": int(len(lidas)),
              "gravacoes_distintas": int(lidas.gravacao.nunique()),
              "por_divisao_da_gravacao": lidas.divisao_da_gravacao.value_counts().to_dict(),
              "gravacoes_por_divisao": lidas.groupby("divisao_da_gravacao").gravacao.nunique().to_dict(),
              "imagens_do_mesmo_dia_de_video_de_teste": int(df.mesmo_dia_de_video_de_teste.sum()),
              "periodo": [str(lidas.osd.min()), str(lidas.osd.max())] if len(lidas) else None,
              "fundos_conferidos_a_vista": FUNDOS_A_VISTA}
    util.salvar_json(resumo, SAIDAS / "sinteticos_origem.json")
    print(resumo)


if __name__ == "__main__":
    main()
