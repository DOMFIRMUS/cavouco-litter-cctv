"""Sensibilidade do efeito da estação chuvosa à definição dos meses (Artigo 2, H4).

Os modelos de 04_modelo_contagens.py usam a estação chuvosa de abril a agosto. Nas Normais 1991–2020 do INMET para
Recife (Curado, 82900) março também passa da média mensal, e a janela de seis meses mais chuvosa é março–agosto.
Aqui o modelo principal (cruzamentos para jusante, todas as classes; NB2, erros-padrão agrupados por dia) é
reajustado com as duas definições, completo e sem os termos de chuva de 3 e 72 h, e se registra a razão de taxa da
estação chuvosa em cada caso.

Saída: saidas/sensibilidade_estacao.json
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, estatistica as est, util  # noqa: E402

DEFINICOES = {"abr_ago": (4, 8), "mar_ago": (3, 8)}
TERMO = "C(chuvosa)[T.True]"


def main():
    util.baixar_prioridade()
    spec = importlib.util.spec_from_file_location("modelo_contagens", Path(__file__).resolve().parent / "04_modelo_contagens.py")
    m04 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m04)
    s0 = m04.preparar()
    y = m04.RESPOSTAS["jus_total"]
    out = {"resposta": y, "n_janelas": int(len(s0)), "definicoes": {}}
    for nome, (a, b) in DEFINICOES.items():
        s = s0.assign(chuvosa=s0.mes.between(a, b))
        r = {"meses": [a, b], "frac_janelas_chuvosa": float(s.chuvosa.mean())}
        for rotulo, chuva in (("completo", None), ("sem_chuva", [])):
            res = est.ajustar_nb(s, m04.formula(s, y, chuva=chuva), esforco="esforco_min", grupo="dia")
            r[rotulo] = {k: float(v) for k, v in est.razoes_taxa(res).loc[TERMO].items()}
            r[rotulo]["familia"] = res.familia
        out["definicoes"][nome] = r
        print(nome, r, flush=True)
    util.salvar_json(out, config.ARTIGO2 / "saidas" / "sensibilidade_estacao.json")


if __name__ == "__main__":
    main()
