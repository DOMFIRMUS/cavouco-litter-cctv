"""Valida as contagens automáticas contra as contagens manuais (Artigo 1).

As gravações que contêm os trechos de validação (``DADOS/validacao_contagem/trechos.csv``)
são processadas a 1 qps (``--passo-dia 1``) numa pasta própria
(``TRABALHO/val_1qps``). Este script:

1. subamostra as detecções a 1, 2, 3 e 5 s entre quadros e roda cada
   rastreador (com e sem costura de trilhas);
2. conta os cruzamentos da linha dentro da janela de cada trecho, por sentido
   e classe;
3. compara com os eventos marcados à mão (``DADOS/validacao_contagem/<anotador>/*.csv``):
   casamento de eventos por sentido e tempo (±20 s) → precisão e revocação;
   por trecho: erro de contagem, concordância de Bland–Altman (viés e limites
   de 95 %) e coeficiente de concordância de Lin (CCC).

Sem contagens manuais, grava só as contagens automáticas e marca a validação
como pendente. Saídas: saidas/tabelas/validacao_*.csv e saidas/validacao_resumo.json.

Classes do anotador → classes do detector: 1 garrafa PET e 2 outro plástico →
plastic; 3 não plástico → non-plastic; 4 indeterminado → unidentified.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, contagem, geometria, trilhas, util  # noqa: E402

VAL = config.TRABALHO / "val_1qps"
SAIDAS = config.ARTIGO1 / "saidas"
DIR_MANUAL = config.DADOS / "validacao_contagem"
PASSOS = [1, 2, 3, 5]
RASTR = ["deriva", "kalman_sem_deriva", "iou_sort", "centroide", "bytetrack"]
JANELA_EVENTO_S = 20.0


def contar_trecho(tr, passo, nome, costura):
    pasta = VAL / "proc" / tr.id[:6] / tr.id
    det = pd.read_parquet(pasta / "det.parquet")
    q = pd.read_parquet(pasta / "quadros.parquet")
    # a mesma configuração de rastreamento das séries do Artigo 2 (trilhas.rastrear)
    trs = trilhas.rastrear(det, trilhas.quadros_detectados(q, passo), nome, passo=passo, costura=costura)
    geom = geometria.da_vista(int(tr.vista))
    res = contagem.filtrar_contaveis(contagem.resumir(trs, geom))
    if not len(res):
        return res
    return res[(res.t_cruz >= tr.k0) & (res.t_cruz < tr.k1)]


def casar(auto: pd.DataFrame, man: pd.DataFrame) -> dict:
    est = sorted(zip(auto.t_cruz, auto.cruzamento)) if len(auto) else []
    ver = sorted(zip(man.k_rel_abs, man.sentido_num)) if len(man) else []
    usados, vp = set(), 0
    for t, s in est:
        c = [j for j, (tv, sv) in enumerate(ver) if j not in usados and sv == s and abs(tv - t) <= JANELA_EVENTO_S]
        if c:
            usados.add(min(c, key=lambda j: abs(ver[j][0] - t))); vp += 1
    return {"n_auto": len(est), "n_manual": len(ver), "vp": vp}


def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return np.nan
    sxy = np.cov(x, y, bias=True)[0, 1]
    return float(2 * sxy / (x.var() + y.var() + (x.mean() - y.mean()) ** 2))


def ler_manuais() -> tuple[pd.DataFrame, dict]:
    """Eventos manuais e trechos contados, por anotador (DADOS/validacao_contagem/<anotador>/).

    Se houver contagem_TODOS_*.csv, vale o mais recente (a ferramenta exporta tudo de uma vez); senão, o arquivo
    mais recente de cada trecho (T??_<id>_<anotador>.csv). Trechos contados são os marcados como concluídos (linha
    com sentido "concluido"), o que separa "sem cruzamentos" de "não contado"; em arquivos antigos, sem essa
    marca, só os trechos com algum evento."""
    eventos, contados = [], {}
    for pasta in sorted(p for p in DIR_MANUAL.iterdir() if p.is_dir()):
        todos = sorted(pasta.glob("contagem_TODOS_*.csv"), key=lambda f: f.stat().st_mtime)
        if todos:
            arqs = [todos[-1]]
        else:
            ultimo = {}
            for f in sorted(pasta.glob("T??_*.csv"), key=lambda f: f.stat().st_mtime):
                ultimo[f.name[:16]] = f                    # "T24_202605301600"
            arqs = list(ultimo.values())
        if not arqs:
            continue
        d = pd.concat([pd.read_csv(f, dtype={"trecho": str}) for f in arqs], ignore_index=True)
        marcados = set(d.loc[d.sentido == "concluido", "trecho"])
        if not marcados and not todos:
            # arquivos sem a marca de concluído: só valem os trechos com algum evento (um arquivo vazio pode ter
            # sido exportado antes da contagem)
            marcados = set(d.loc[d.sentido.isin(["jusante", "montante"]), "trecho"])
        d = d[d.sentido.isin(["jusante", "montante"])].copy()
        d["anotador_pasta"] = pasta.name
        eventos.append(d)
        contados[pasta.name] = sorted(marcados)
    man = pd.concat(eventos, ignore_index=True) if eventos else pd.DataFrame(columns=["trecho", "anotador_pasta"])
    if len(man):
        man["sentido_num"] = np.where(man.sentido == "jusante", 1, -1)
        man["k_rel_abs"] = man.k0 + man.quadro
    return man, contados


def main():
    util.baixar_prioridade()
    trechos = pd.read_csv(DIR_MANUAL / "trechos.csv")
    linhas = []
    for tr in trechos.itertuples():
        if not (VAL / "proc" / tr.id[:6] / tr.id / "det.parquet").exists():
            continue
        for p in PASSOS:
            for nome in RASTR:
                for cost in (False, True):
                    r = contar_trecho(tr, p, nome, cost)
                    # mesmo nome de trecho usado pela ferramenta de contagem manual (06)
                    linhas.append({"trecho": f"T{tr.Index + 1:02d}_{tr.id[:12]}", "id": tr.id, "vista": tr.vista, "passo_s": p,
                                   "rastreador": nome, "costura": cost,
                                   "jus": int((r.cruzamento > 0).sum()) if len(r) else 0,
                                   "mon": int((r.cruzamento < 0).sum()) if len(r) else 0,
                                   "plast": int((r.classe == 1).sum()) if len(r) else 0,
                                   "eventos": list(zip(r.t_cruz.round(1), r.cruzamento)) if len(r) else []})
    auto = pd.DataFrame(linhas)
    (SAIDAS / "tabelas").mkdir(parents=True, exist_ok=True)
    auto.drop(columns="eventos").to_csv(SAIDAS / "tabelas" / "validacao_contagens_automaticas.csv", index=False)
    man, contados = ler_manuais()
    resumo = {"n_trechos": int(trechos.shape[0]), "n_trechos_processados": int(auto.trecho.nunique()) if len(auto) else 0,
              "trechos_contados": contados,
              "status": "pendente: sem contagens manuais" if not any(contados.values()) else "ok"}
    if any(contados.values()) and len(auto):
        comp = []
        for anot, contados_a in contados.items():
            m_a = man[man.anotador_pasta == anot]
            sub = auto[auto.trecho.isin(contados_a)]     # só trechos contados por este anotador e já processados
            for (p, nome, cost), g in sub.groupby(["passo_s", "rastreador", "costura"]):
                tot = {"n_auto": 0, "n_manual": 0, "vp": 0}; por_trecho = []
                for r in g.itertuples():
                    m = m_a[m_a.trecho == r.trecho]
                    a = pd.DataFrame(r.eventos, columns=["t_cruz", "cruzamento"])
                    c = casar(a, m)
                    for k in tot:
                        tot[k] += c[k]
                    por_trecho.append((c["n_auto"], c["n_manual"]))
                pa = np.array(por_trecho, float)
                dif = pa[:, 0] - pa[:, 1]
                comp.append({"anotador": anot, "n_trechos": len(g), "passo_s": p, "rastreador": nome, "costura": cost,
                             **tot,
                             "precisao": tot["vp"] / tot["n_auto"] if tot["n_auto"] else np.nan,
                             "revocacao": tot["vp"] / tot["n_manual"] if tot["n_manual"] else np.nan,
                             "vies_bland_altman": float(dif.mean()),
                             "loa_inf": float(dif.mean() - 1.96 * dif.std(ddof=1)) if len(dif) > 1 else np.nan,
                             "loa_sup": float(dif.mean() + 1.96 * dif.std(ddof=1)) if len(dif) > 1 else np.nan,
                             "ccc_lin": ccc(pa[:, 0], pa[:, 1]),
                             "erro_total_rel": (tot["n_auto"] - tot["n_manual"]) / tot["n_manual"] if tot["n_manual"] else np.nan})
        comp = pd.DataFrame(comp)
        comp.to_csv(SAIDAS / "tabelas" / "validacao_comparacao.csv", index=False)
        resumo["comparacao"] = comp.to_dict(orient="records")
        print(comp.round(3).to_string())
    util.salvar_json(resumo, SAIDAS / "validacao_resumo.json")
    print(resumo["status"])


if __name__ == "__main__":
    main()
