"""Validação do rastreamento e da contagem com as anotações humanas do PROSHEA (Artigo 1), sem contagem manual nova.

As 2.615 imagens anotadas vêm de sequências quase contínuas dos vídeos (97 % a 1 s do quadro anterior), então as
caixas desenhadas pela equipe formam trajetórias. Este script:

1. liga as caixas humanas de quadros consecutivos em trajetórias de referência (``ligar_caixas``: atribuição
   húngara pela distância à posição extrapolada, lacunas de até 5 s) e registra as associações ambíguas;
2. conta os cruzamentos de referência com a mesma regra do contador (``contagem.resumir``) e a geometria da vista;
3. rastreador sobre trajetórias reais: entrega as caixas humanas (confiança alta) a cada rastreador, subamostradas a
   1, 2, 3 e 5 s, e compara os cruzamentos com os de referência (os 59 vídeos: o rastreador não é treinado);
4. contador completo: detector + rastreador + contagem nas gravações dos vídeos de teste (principal) e de validação
   (secundário: usados só na parada antecipada do treino), processadas a 1 qps em TRABALHO/val_1qps
   (RODAR_VALIDACAO_1QPS.bat), comparados aos cruzamentos de referência dentro dos trechos anotados.

Saídas: saidas/tabelas/validacao_anotacoes_{referencia,rastreador,contador}.csv e saidas/validacao_anotacoes.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, contagem, geometria, trilhas, util  # noqa: E402

SAIDAS = config.ARTIGO1 / "saidas"
VAL = config.TRABALHO / "val_1qps"
PASSOS = [1, 2, 3, 5]
RASTR = ["deriva", "kalman_sem_deriva", "iou_sort", "centroide", "bytetrack"]
LACUNA_MAX = 5.0           # s sem anotação que ainda ligam caixas da mesma trajetória / do mesmo trecho anotado
MARGEM = 5.0               # s em torno do trecho anotado em que um cruzamento automático ainda é avaliado


def caixas_humanas() -> pd.DataFrame:
    """Uma linha por caixa anotada: vídeo, gravação, vista, divisão, k (s), caixa em 1920x1080 e classe."""
    m = pd.read_csv(config.DADOS / "anotacoes" / "proshea_metadados.csv")
    m["id"] = m.arquivo.fillna("").str.extract(r"(\d{14}_\d{14})")[0]
    vis = pd.read_csv(config.DADOS / "vistas" / "vistas.csv")
    m = m.merge(vis[["id", "vista"]], on="id", how="left").dropna(subset=["indice", "id"])
    linhas = []
    for r in m.itertuples():
        p = Path(config.no_disco_atual(r.rotulo))       # caminhos gravados com a letra antiga do disco de dados
        a = np.loadtxt(p, ndmin=2) if p.exists() and p.stat().st_size else np.zeros((0, 5))
        base = {"id": r.id, "vista": int(r.vista), "divisao": r.split_video, "k": int(r.indice)}
        if not len(a):
            linhas.append({**base, "cls": -1})          # quadro anotado sem lixo (fundo)
        for c, x, y, w, h in a:
            linhas.append({**base, "cls": int(c), "x1": (x - w / 2) * 1920, "y1": (y - h / 2) * 1080,
                           "x2": (x + w / 2) * 1920, "y2": (y + h / 2) * 1080})
    return pd.DataFrame(linhas)


def blocos(ks: np.ndarray) -> list[tuple[int, int]]:
    """Trechos anotados contínuos (lacunas <= LACUNA_MAX)."""
    ks = np.unique(ks)
    cortes = np.where(np.diff(ks) > LACUNA_MAX)[0]
    ini = np.r_[0, cortes + 1]; fim = np.r_[cortes, len(ks) - 1]
    return [(int(ks[a]), int(ks[b])) for a, b in zip(ini, fim)]


def ligar_caixas(cx: pd.DataFrame) -> tuple[list[dict], int]:
    """Trajetórias de referência a partir das caixas humanas de um vídeo; devolve também o número de associações
    ambíguas (caixa com duas trajetórias candidatas, ou o contrário)."""
    ativas, feitas, amb = [], [], 0
    for k, g in cx[cx.cls >= 0].groupby("k"):
        b = g[["x1", "y1", "x2", "y2"]].to_numpy(float); cl = g.cls.to_numpy(int)
        c = np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]
        lado = np.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
        feitas += [t for t in ativas if k - t["t"][-1] > LACUNA_MAX]
        ativas = [t for t in ativas if k - t["t"][-1] <= LACUNA_MAX]
        usados = set()
        if ativas:
            pred, porta = [], []
            for t in ativas:
                dt = k - t["t"][-1]
                v = (t["c"][-1] - t["c"][-2]) / (t["t"][-1] - t["t"][-2]) if len(t["t"]) >= 2 else np.zeros(2)
                pred.append(t["c"][-1] + v * dt)
                porta.append(max(40.0, t["lado"][-1]) + (20.0 if len(t["t"]) >= 2 else 60.0) * dt)
            D = np.linalg.norm(np.array(pred)[:, None, :] - c[None, :, :], axis=2)
            ok = D <= np.array(porta)[:, None]
            amb += int((ok.sum(1) > 1).sum() + (ok.sum(0) > 1).sum())
            li, co = linear_sum_assignment(np.where(ok, D, 1e9))
            for i, j in zip(li, co):
                if ok[i, j]:
                    t = ativas[i]
                    t["t"].append(k); t["c"].append(c[j]); t["caixa"].append(b[j]); t["lado"].append(lado[j])
                    t["cls"].append(cl[j]); usados.add(j)
        for j in range(len(b)):
            if j not in usados:
                ativas.append({"t": [k], "c": [c[j]], "caixa": [b[j]], "lado": [lado[j]], "cls": [cl[j]]})
    feitas += ativas
    out = []
    for i, t in enumerate(feitas):
        bb = np.array(t["caixa"])
        out.append({"id": i, "t": np.array(t["t"], float), "cx": (bb[:, 0] + bb[:, 2]) / 2, "cy": (bb[:, 1] + bb[:, 3]) / 2,
                    "w": bb[:, 2] - bb[:, 0], "h": bb[:, 3] - bb[:, 1], "conf": np.ones(len(bb)),
                    "cls": np.array(t["cls"], int)})
    return out, amb


def casar(auto: pd.DataFrame, ref: pd.DataFrame, janela: float) -> int:
    """Pares (automático, referência) do mesmo sentido com |Δt| <= janela, por atribuição húngara."""
    if not len(auto) or not len(ref):
        return 0
    dt = np.abs(auto.t_cruz.to_numpy()[:, None] - ref.t_cruz.to_numpy()[None, :])
    mesmo = auto.cruzamento.to_numpy()[:, None] == ref.cruzamento.to_numpy()[None, :]
    ok = (dt <= janela) & mesmo
    li, co = linear_sum_assignment(np.where(ok, dt, 1e9))
    return int(sum(ok[i, j] for i, j in zip(li, co)))


def dentro(df: pd.DataFrame, bl: list[tuple[int, int]], margem: float = 0.0) -> pd.DataFrame:
    if not len(df):
        return df
    m = np.zeros(len(df), bool)
    for a, b in bl:
        m |= (df.t_cruz >= a - margem).to_numpy() & (df.t_cruz <= b + margem).to_numpy()
    return df[m]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de Wilson (95 %) para uma proporção k/n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def metricas(linhas: list[dict], chaves: list[str]) -> pd.DataFrame:
    d = pd.DataFrame(linhas)
    out = []
    for k, g in d.groupby(chaves):
        na, nr, vp = int(g.n_auto.sum()), int(g.n_ref.sum()), int(g.vp.sum())
        dif = (g.n_auto - g.n_ref).to_numpy(float)
        (pi, ps), (ri, rs) = wilson(vp, na), wilson(vp, nr)
        out.append({**dict(zip(chaves, k if isinstance(k, tuple) else (k,))), "n_videos": len(g), "n_ref": nr,
                    "n_auto": na, "vp": vp, "precisao": vp / na if na else np.nan, "precisao_ic_inf": pi,
                    "precisao_ic_sup": ps, "revocacao": vp / nr if nr else np.nan, "revocacao_ic_inf": ri,
                    "revocacao_ic_sup": rs, "erro_contagem_rel": (na - nr) / nr if nr else np.nan,
                    "vies_por_video": float(dif.mean()),
                    "loa_inf": float(dif.mean() - 1.96 * dif.std(ddof=1)) if len(dif) > 1 else np.nan,
                    "loa_sup": float(dif.mean() + 1.96 * dif.std(ddof=1)) if len(dif) > 1 else np.nan})
    return pd.DataFrame(out)


def main():
    util.baixar_prioridade()
    cx = caixas_humanas()
    geo = geometria.carregar()
    ref_linhas, rast, cont, resumo_ref = [], [], [], []
    for vid, g in cx.groupby("id"):
        vista = int(g.vista.iat[0]); gm = geo.get(vista, {})
        if not gm.get("valida", False) or not gm.get("linha"):
            continue
        geom = geometria.da_vista(vista)
        bl = blocos(g.k.to_numpy())
        refs, amb = ligar_caixas(g)
        rr = contagem.resumir(refs, geom) if refs else pd.DataFrame()
        ref = rr[rr.cruzamento != 0] if len(rr) else rr
        resumo_ref.append({"id": vid, "vista": vista, "divisao": g.divisao.iat[0], "quadros": int(g.k.nunique()),
                           "caixas": int((g.cls >= 0).sum()), "trechos": len(bl), "trajetorias": len(refs),
                           "cruzamentos_ref": int(len(ref)), "associacoes_ambiguas": amb})
        # (3) rastreador sobre as caixas humanas, subamostradas
        det = g[g.cls >= 0].assign(conf=0.9)[["k", "x1", "y1", "x2", "y2", "conf", "cls"]]
        for p in PASSOS:
            ks = np.concatenate([np.arange(a - a % p + (p if a % p else 0), b + 1, p) for a, b in bl])
            for nome in RASTR:
                for cost in (False, True):
                    trs = trilhas.rastrear(det, ks, nome, passo=p, costura=cost)
                    au = contagem.filtrar_contaveis(contagem.resumir(trs, geom)) if trs else pd.DataFrame()
                    rast.append({"id": vid, "divisao": g.divisao.iat[0], "passo_s": p, "rastreador": nome,
                                 "costura": cost, "n_ref": len(ref), "n_auto": len(au),
                                 "vp": casar(au, ref, 10.0 + p)})
        # (4) contador completo, nas gravações de teste e validação processadas a 1 qps
        pasta = VAL / "proc" / vid[:6] / vid
        if g.divisao.iat[0] in ("test", "val") and (pasta / "det.parquet").exists():
            det_a = pd.read_parquet(pasta / "det.parquet"); q = pd.read_parquet(pasta / "quadros.parquet")
            for p in PASSOS:
                ks = trilhas.quadros_detectados(q, p)
                for nome in RASTR:
                    for cost in (False, True):
                        trs = trilhas.rastrear(det_a, ks, nome, passo=p, costura=cost)
                        au = contagem.filtrar_contaveis(contagem.resumir(trs, geom)) if trs else pd.DataFrame()
                        au = dentro(au, bl, MARGEM)
                        cont.append({"id": vid, "divisao": g.divisao.iat[0], "passo_s": p, "rastreador": nome,
                                     "costura": cost, "n_ref": len(ref), "n_auto": len(au),
                                     "vp": casar(au, ref, 10.0 + p)})
    ref_df = pd.DataFrame(resumo_ref)
    (SAIDAS / "tabelas").mkdir(parents=True, exist_ok=True)
    ref_df.to_csv(SAIDAS / "tabelas" / "validacao_anotacoes_referencia.csv", index=False)
    # o ajuste dos parâmetros do rastreador usou só os vídeos de treino: avaliação separada para treino e para os
    # vídeos fora do ajuste (teste e validação)
    for r in rast:
        r["conjunto"] = "ajuste (treino)" if r["divisao"] == "train" else "avaliacao (teste+validacao)"
    m_r = metricas(rast, ["conjunto", "passo_s", "rastreador", "costura"])
    m_r.to_csv(SAIDAS / "tabelas" / "validacao_anotacoes_rastreador.csv", index=False)
    # contador completo: teste (principal), validação e os dois juntos (vídeos que o detector não viu no treino)
    cont += [{**r, "divisao": "teste+validacao"} for r in cont]
    m_c = metricas(cont, ["divisao", "passo_s", "rastreador", "costura"]) if cont else pd.DataFrame()
    m_c.to_csv(SAIDAS / "tabelas" / "validacao_anotacoes_contador.csv", index=False)
    resumo = {"videos": int(len(ref_df)), "videos_por_divisao": ref_df.divisao.value_counts().to_dict(),
              "trajetorias_ref": int(ref_df.trajetorias.sum()), "cruzamentos_ref": int(ref_df.cruzamentos_ref.sum()),
              "cruzamentos_ref_por_divisao": ref_df.groupby("divisao").cruzamentos_ref.sum().to_dict(),
              "associacoes_ambiguas": int(ref_df.associacoes_ambiguas.sum()),
              "associacoes_ambiguas_fora_do_ajuste": int(ref_df[ref_df.divisao != "train"].associacoes_ambiguas.sum()),
              "gravacoes_1qps_avaliadas": int(len({r["id"] for r in cont})),
              "parametros_rastreador": {"sigma_acel": 6.0, "sigma_v0": 25.0,
                                        "ajuste": "grade sobre as trajetórias humanas dos vídeos de treino"},
              "rastreador": m_r.to_dict(orient="records"), "contador": m_c.to_dict(orient="records")}
    util.salvar_json(resumo, SAIDAS / "validacao_anotacoes.json")
    print(ref_df.groupby("divisao")[["quadros", "caixas", "trajetorias", "cruzamentos_ref", "associacoes_ambiguas"]].sum())
    for conj, sel in m_r[m_r.costura].groupby("conjunto"):
        print(conj, "— revocação (precisão) com costura")
        tab = sel.pivot(index="rastreador", columns="passo_s", values="revocacao").round(2).astype(str) + " (" + \
            sel.pivot(index="rastreador", columns="passo_s", values="precisao").round(2).astype(str) + ")"
        print(tab.to_string())
    if len(m_c):
        print(m_c[m_c.costura & (m_c.rastreador == "deriva")].round(2).to_string())


if __name__ == "__main__":
    main()
