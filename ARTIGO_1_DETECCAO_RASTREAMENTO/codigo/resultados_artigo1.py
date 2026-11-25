"""Coletor do Artigo 1: lê as saídas e grava os números do manuscrito.

saidas/resultados_artigo1.json        valores brutos
saidas/resultados_artigo1_texto.json  {chave: texto formatado} para os {{marcadores}} do manuscrito
                                      (inclui TABLE_VISTAS e TABLE_DATASET em Markdown)
Chaves ausentes ficam fora do JSON; o construtor do manuscrito as acusa como [[chave]].
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, util  # noqa: E402

SAI = config.ARTIGO1 / "saidas"
MESES_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
            "November", "December"]


def pct(x, d=1):
    return f"{100 * x:.{d}f} %"


def num(x, d=0):
    s = f"{x:,.{d}f}"
    return s.replace("-", "−")


def sentido_no_acervo(T: dict):
    """Sentido dos cruzamentos contados e da deriva superficial no acervo inteiro, por vista: confere a seta de
    jusante de cada enquadramento (DADOS/vistas/geometria_vistas.yaml)."""
    arq = config.DADOS / "series" / "serie_10min.parquet"
    if not arq.exists():
        return
    s = pd.read_parquet(arq)
    g = s.groupby("vista")[["n_total_jus", "n_total_mon"]].sum()
    tot = g.n_total_jus + g.n_total_mon
    T["dir_n_cruz"] = num(int(tot.sum()))
    T["dir_frac_cruz_mon"] = pct(g.n_total_mon.sum() / tot.sum(), 1)
    fr = g.n_total_jus / tot
    T["dir_frac_cruz_min"] = pct(fr.min(), 0); T["dir_frac_cruz_max"] = pct(fr.max(), 0)
    # janelas com a superfície em movimento (|deriva| > 2 px/s, o limiar de 01_deriva_mare.py do Artigo 2)
    m = s[s.fluxo_eixo.abs() > 2]
    fd = m.groupby("vista").fluxo_eixo.apply(lambda x: (x > 0).mean())
    T["dir_frac_deriva_min"] = pct(fd.min(), 0); T["dir_frac_deriva_max"] = pct(fd.max(), 0)


def material_suplementar(T: dict):
    """Tabelas do material suplementar (chaves TABLE_S_*) e versões das bibliotecas."""
    from importlib.metadata import PackageNotFoundError, version
    for pacote in ("ultralytics", "torch", "openvino", "av", "opencv-python"):
        try:
            T[f"versao_{pacote.replace('-', '_')}"] = version(pacote)
        except PackageNotFoundError:
            pass
    f2 = lambda x: "—" if pd.isna(x) else f"{x:.2f}"  # noqa: E731
    # S1: ajustes do treino (iguais para todos os modelos, exceto o tamanho de entrada)
    arg = config.TRABALHO / "treinos" / "yolo11n_640_por_video" / "args.yaml"
    if arg.exists():
        a = yaml.safe_load(arg.read_text(encoding="utf-8"))
        itens = [("epochs", "Maximum number of epochs"), ("patience", "Early stopping: epochs without improvement"),
                 ("batch", "Batch size"), ("imgsz", "Input size (px, letterboxed)"),
                 ("optimizer", "Optimiser (chosen automatically by Ultralytics)"), ("lr0", "Initial learning rate"),
                 ("lrf", "Final learning rate (fraction of the initial)"), ("momentum", "Momentum (β1)"),
                 ("weight_decay", "Weight decay"), ("warmup_epochs", "Warm-up epochs"),
                 ("warmup_bias_lr", "Warm-up bias learning rate"),
                 ("mosaic", "Mosaic probability"), ("close_mosaic", "Mosaic switched off in the last epochs"),
                 ("fliplr", "Horizontal flip probability"), ("flipud", "Vertical flip probability"),
                 ("degrees", "Rotation (degrees)"), ("translate", "Translation (fraction)"),
                 ("scale", "Scale jitter (gain)"), ("hsv_h", "Hue jitter (fraction)"),
                 ("hsv_s", "Saturation jitter (fraction)"), ("hsv_v", "Brightness jitter (fraction)"),
                 ("seed", "Random seed")]
        # 'erasing' (0,4 no args.yaml) fica de fora: no Ultralytics 8.4.188 só o ClassificationDataset o usa
        # (data/dataset.py), e os detectores nunca o aplicaram.
        # optimizer=auto (02_treinar_detectores.py não passa optimizer): com até 10.000 iterações o Ultralytics
        # 8.4.188 escolhe AdamW com β1 = 0,9 fixo e não usa args.momentum (engine/trainer.py, build_optimizer).
        # Só optimizer, lr0 e warmup_bias_lr (= 0) voltam para args, e é assim que o args.yaml do treino retomado
        # os traz; momentum fica com o padrão 0,937, nunca usado (na retomada volta o otimizador salvo, com β1 = 0,9).
        auto_adamw = a.get("optimizer") == "AdamW" and a.get("warmup_bias_lr") == 0.0
        linhas = ["| Setting | Value |", "|---|---|"]
        for k, rot in itens:
            if k in a:
                v = a[k]
                if k == "momentum" and auto_adamw:
                    rot, v = "AdamW β1 (set by the automatic optimiser choice)", 0.9
                linhas.append(f"| {rot} | {v:.4g} |" if isinstance(v, float) else f"| {rot} | {v} |")
        T["TABLE_S_TREINO"] = ("Table: Training settings, the same for all detectors except the input size of YOLO11n "
                               "at 960 px. Training ran on the CPU (Intel Core i5-12450H). {#tab:s_treino}\n\n"
                               + "\n".join(linhas))
    # S2: conjunto externo do pré-treino, por fonte
    ext = config.TRABALHO / "dataset_proshea" / "externo"
    if (ext / "train" / "images").exists():
        fontes = {"turbido": "Turbid rivers: floating waste and aquatic vegetation [@Radam2026]",
                  "rf_floating-litter-detection_v4": "Floating litter detection, v4 [@RoboflowKylili4]",
                  "rf_floating_garbage-detection_v7": "Floating garbage detection, v7 [@RoboflowGarbage7]",
                  "rf_flow_img_train_v2": "FloW-Img, v2 [@Cheng2021; @RoboflowFlow2]",
                  "sintetico": "Synthetic images of this camera, PROSHEA [@RoboflowGarbageKgarg1]"}
        cont = {}
        for sub in ("train", "val", "test"):
            for f in os.scandir(ext / sub / "images"):
                if f.name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    m_ = re.match(r"(rf_[A-Za-z_-]+_v\d+|[a-z]+)_", f.name)
                    k = m_.group(1) if m_ else "?"
                    cont[(k, sub)] = cont.get((k, sub), 0) + 1
        linhas = ["| Source | Training | Validation | Test |", "|---|---|---|---|"]
        for k, rot in fontes.items():
            linhas.append(f"| {rot} | " + " | ".join(num(cont.get((k, s), 0)) for s in ("train", "val", "test")) + " |")
        linhas.append("| Total | " + " | ".join(num(sum(v for (k, s_), v in cont.items() if s_ == s))
                                              for s in ("train", "val", "test")) + " |")
        T["TABLE_S_EXTERNO"] = (
            "Table: Images used to pre-train YOLO11n before fine-tuning on the PROSHEA annotations. All sources are "
            "licensed CC BY 4.0; their litter classes were merged into one, and river vegetation, where annotated, "
            "kept as a second class. The Roboflow collections were sampled to at most 2,500 training and 500 "
            "validation images each. {#tab:s_externo}\n\n" + "\n".join(linhas))
    # S3: detecção por tamanho
    dt_ = SAI / "tabelas" / "deteccao_por_tamanho.csv"
    if dt_.exists():
        t = pd.read_csv(dt_)
        rot = {"yolo11n_640_por_video": "Video-level split", "yolo11n_640_roboflow_por_quadro": "Frame-level split"}
        linhas = ["| Training and test split | Box side (px) | Reference boxes | Recall | Detections | Precision |",
                  "|---|---|---|---|---|---|"]
        for r in t[t.modelo.isin(list(rot))].itertuples():
            fx = r.faixa_px.replace("-inf", "+").replace("0-32", "< 32").replace("128+", "> 128").replace("-", "–")
            linhas.append(f"| {rot[r.modelo]} | {fx} | {r.n_gt} | {f2(r.revocacao)} | {r.n_pred} | {f2(r.precisao)} |")
        # lado = √(w·h) na escala 1920 x 1080; o pareamento (IoU ≥ 0,5) vem antes das faixas, e a revocação usa a
        # faixa da caixa de referência e a precisão a da detecção (03_avaliar_detectores.py, por_tamanho)
        T["TABLE_S_TAMANHO"] = (
            "Table: Class-agnostic recall and precision of YOLO11n by box side √(w·h) in the 1920 × 1080 frame, at the "
            "operating confidence of 0.35 and IoU ≥ 0.5, each model on the test subset of its split. Recall is binned "
            "by the side of the reference box and precision by that of the detection, so a reference box can be "
            "matched by a detection of another bin. {#tab:s_tamanho}\n\n" + "\n".join(linhas))
    # S4: trajetórias de referência por subconjunto
    vr = SAI / "tabelas" / "validacao_anotacoes_referencia.csv"
    if vr.exists():
        r_ = pd.read_csv(vr)
        nome = {"train": "Training", "val": "Validation", "test": "Test"}
        linhas = ["| Videos of the subset | Videos | Annotated frames | Boxes | Reference trajectories | "
                  "Reference crossings | Ambiguous links |", "|---|---|---|---|---|---|---|"]
        for d in ("train", "val", "test"):
            g = r_[r_.divisao == d]
            linhas.append(f"| {nome[d]} | {len(g)} | {num(g.quadros.sum())} | {num(g.caixas.sum())} | "
                          f"{num(g.trajetorias.sum())} | {num(g.cruzamentos_ref.sum())} | {num(g.associacoes_ambiguas.sum())} |")
        # associações ambíguas: linhas + colunas da matriz de candidatos com mais de um par dentro da porta
        # (07b_validar_com_anotacoes.py, ligar_caixas)
        T["TABLE_S_REF"] = (
            "Table: Reference trajectories linked from the human boxes of the annotated videos in the counting framings, "
            "by subset of the video-level split. Ambiguous links count the boxes with more than one candidate "
            "trajectory and the trajectories with more than one candidate box within the linking gate. "
            "{#tab:s_ref}\n\n" + "\n".join(linhas))
    # quadros anotados que seguem o anterior da mesma gravação a exatamente 1 s
    meta = pd.read_csv(config.DADOS / "anotacoes" / "proshea_metadados.csv", parse_dates=["osd"])
    meta = meta.dropna(subset=["osd", "arquivo"]).sort_values(["arquivo", "osd"])
    d = meta.groupby("arquivo").osd.diff().dt.total_seconds().dropna()
    T["va_frac_1s"] = pct((d == 1).mean(), 0)
    # parâmetros de referência do experimento controlado (velocidades medidas no acervo)
    vr = SAI / "velocidades_reais.json"
    if vr.exists():
        v = util.ler_json(vr)
        T["sint_vel_ref"] = f"{v['vel_media']:.0f}"; T["sint_vel_desvio"] = f"{v['vel_desvio']:.0f}"
        T["sint_tam_mediana"] = f"{v['tam_mediana']:.0f}"
        n = re.search(r"(\d+) caixas", v.get("fonte_tamanho", ""))
        if n:
            T["sint_n_caixas"] = num(int(n.group(1)))
        if v.get("n_trilhas"):                # trilhas de lixo do acervo inteiro da vista 3 (05a, desde 24/11/2026)
            T["sint_n_trilhas"] = num(v["n_trilhas"]); T["sint_n_trilhas_mov"] = num(v["n_trilhas_movimento"])
            T["sint_n_janelas_desvio"] = num(v["n_janelas_desvio"]); T["sint_n_dias"] = num(v["n_dias"])
            i0, i1 = pd.Timestamp(v["inicio"]), pd.Timestamp(v["fim"])
            T["sint_periodo"] = f"{MESES_EN[i0.month - 1]} {i0.year} to {MESES_EN[i1.month - 1]} {i1.year}"
            T["sint_frac_acima_100"] = pct(v["frac_acima_100"], 0)
            th = v.get("trajetorias_humanas", {})
            if "3" in th:
                T["sint_vel_humanas_f3"] = f"{th['3']['mediana']:.0f}"; T["sint_n_humanas_f3"] = num(th["3"]["n"])
            if "2" in th:
                T["sint_vel_humanas_f2"] = f"{th['2']['mediana']:.0f}"; T["sint_n_humanas_f2"] = num(th["2"]["n"])
            if v.get("of_vel_media"):
                T["sint_of_vel_media"] = f"{v['of_vel_media']:.0f}"
    # S5: grade de ajuste do rastreador
    aj = SAI / "tabelas" / "ajuste_rastreador_trajetorias_treino.csv"
    if aj.exists():
        g = pd.read_csv(aj)
        e = g[g.escolhido].iloc[0]
        sem = g[(g.sigma_acel == e.sigma_acel) & (g.sigma_v0 == e.sigma_v0) & g.desvio_max_rel.isna()]
        T["aj_rev2_escolhido"] = f"{e.rev2:.2f}"
        if len(sem):
            T["aj_rev2_sem_limite"] = f"{sem.rev2.iat[0]:.2f}"
        linhas = ["| σa (px s⁻²) | σv0 (px s⁻¹) | Distance limit (box sides) | Recall, 1 s | 2 s | 3 s | 5 s | "
                  "Mean F1, 1–3 s |", "|---|---|---|---|---|---|---|---|"]
        for r in g.itertuples():
            cel = [f"{r.sigma_acel:g}", f"{r.sigma_v0:g}", "none" if pd.isna(r.desvio_max_rel) else f"{r.desvio_max_rel:g}",
                   f2(r.rev1), f2(r.rev2), f2(r.rev3), f2(r.rev5), f2(r.f1_medio_1a3s)]
            if r.escolhido:
                cel = [f"**{c}**" for c in cel]
            linhas.append("| " + " | ".join(cel) + " |")
        T["TABLE_S_AJUSTE"] = (
            f"Table: Grid search of the parameters of the Kalman tracker on the human-annotated trajectories of the "
            f"training videos ({int(g.n_cruzamentos_ref.iat[0])} reference crossings), with tracklet stitching; the "
            f"selected combination is in bold. The measurement noise was {g.sigma_med_rel.iat[0]:g} of the box side "
            f"in all runs. {{#tab:s_ajuste}}\n\n" + "\n".join(linhas))
    # S6: experimento controlado, todas as grades (com costura; média de 5 sementes)
    si_ = SAI / "tabelas" / "sintetico_resultados.csv"
    if si_.exists():
        s = pd.read_csv(si_)
        s = s[s.costura]
        nomes = {"deriva": "Kalman + drift prior", "kalman_sem_deriva": "Kalman, no prior", "centroide": "Centroid",
                 "iou_sort": "SORT (IoU)", "bytetrack": "ByteTrack"}
        ordem = ["deriva", "kalman_sem_deriva", "centroide", "iou_sort", "bytetrack"]
        a = s[s.grade == "A"].groupby(["vel", "rastreador", "dt"]).revocacao.mean().unstack("dt")
        a = a.loc[[(v, r) for v in sorted({i[0] for i in a.index}) for r in ordem if (v, r) in a.index]]
        dts = list(a.columns)
        linhas = ["| Drift speed (px s⁻¹) | Tracker | " + " | ".join(f"{d:g} s" for d in dts) + " |",
                  "|---|---|" + "---|" * len(dts)]
        for (vel, rn), r in a.iterrows():
            linhas.append(f"| {vel:g} | {nomes[rn]} | " + " | ".join(f2(r[d]) for d in dts) + " |")
        T["TABLE_S_SINT_A"] = (
            "Table: Recall of line crossings in the controlled experiment by frame interval and drift speed (grid A; "
            "mean of five seeds, with tracklet stitching). {#tab:s_sint_a}\n\n" + "\n".join(linhas))
        fatores = (("B", "revocacao_det", "Detector recall"), ("C", "taxa_chegada", "Arrival rate (items s⁻¹)"),
                   ("D", "fp_por_quadro", "False positives per frame"))
        linhas = ["| Condition (2-s interval) | " + " | ".join(nomes[r] for r in ordem) + " |", "|---|" + "---|" * 5]
        for gr, col, rot in fatores:
            b = s[(s.grade == gr) & (s.dt == 2)].groupby([col, "rastreador"])[["revocacao", "precisao"]].mean()
            for nivel in sorted({i[0] for i in b.index}):
                nv = f"1/{1 / nivel:.0f}" if col == "taxa_chegada" else f"{nivel:g}"
                linhas.append(f"| {rot} {nv} | " + " | ".join(
                    f"{f2(b.loc[(nivel, r), 'revocacao'])} ({f2(b.loc[(nivel, r), 'precisao'])})" if (nivel, r) in b.index
                    else "—" for r in ordem) + " |")
        T["TABLE_S_SINT_BCD"] = (
            "Table: Recall (and precision) of line crossings in the controlled experiment at the 2-s interval, by "
            "detector recall (grid B), arrival rate (grid C) and false-positive rate (grid D), with the other factors at "
            "their reference values (mean of five seeds, with tracklet stitching). {#tab:s_sint_bcd}\n\n"
            + "\n".join(linhas))


def main():
    R, T = {}, {}
    # --- acervo ---
    inv = pd.read_csv(config.DADOS / "inventario" / "inventario.csv", parse_dates=["inicio", "fim"])
    R["n_gravacoes"] = int(len(inv)); R["horas_acervo"] = float(inv.dur_s.sum() / 3600)
    R["tb_acervo"] = float(inv.bytes.sum() / 1e12)
    t0, t1 = inv.inicio.min(), inv.fim.max()
    T["n_gravacoes"] = num(R["n_gravacoes"]); T["n_horas_acervo"] = num(R["horas_acervo"])
    T["tb_acervo"] = f"{R['tb_acervo']:.2f}"
    T["periodo_acervo"] = f"{MESES_EN[t0.month - 1]} {t0.year} and {MESES_EN[t1.month - 1]} {t1.year}"
    # --- vistas ---
    per = yaml.safe_load((config.DADOS / "vistas" / "periodos_vistas.yaml").read_text(encoding="utf-8"))["vistas"]
    geo = yaml.safe_load((config.DADOS / "vistas" / "geometria_vistas.yaml").read_text(encoding="utf-8"))["vistas"]
    vis = pd.read_csv(config.DADOS / "vistas" / "vistas.csv", parse_dates=["inicio"])
    contaveis = sorted(int(v) for v, g in geo.items() if g.get("valida"))
    T["vistas_contaveis"] = "framings " + ", ".join(str(v) for v in contaveis[:-1]) + f" and {contaveis[-1]}"
    linhas = ["| Framing | Period | Recordings (daytime) | Description | Counting |", "|---|---|---|---|---|"]
    soma = 0
    for v in sorted(int(k) for k in per):
        p = per[v]
        n = int((vis.vista == v).sum()); nd = int(((vis.vista == v) & ~vis.ir).sum())
        soma += n
        periodo = f"{p['desde']} to {p['ate']}" if "desde" in p else "within framing " + str(p.get("dentro_de"))
        desc = {"ecobarreira_aberta": "wide view with a floating litter boom", "zoom_agua_2024": "close view of the water, wall barely visible",
                "zoom_agua_muro_diagonal": "close view of the water, canal wall along the upper left",
                "aberta_muro_plantas": "wider view, wall at the top, foreground vegetation",
                "zoom_agua_2026": "close view of the water, grass bank at the lower right",
                "aberta_2024_preset": "occasional wide preset"}.get(p["nome"], p["nome"])
        linhas.append(f"| {v} | {periodo} | {n:,} ({nd:,}) | {desc} | {'yes' if v in contaveis else 'no'} |")
    # vista 0: gravações fora de todos os períodos de periodos_vistas.yaml, todas em infravermelho (noite de
    # 06/06/2024, véspera da vista 2; jan/2026, quando a câmera ficou em infravermelho também de dia). Ficam sem
    # enquadramento e fora das análises; a linha fecha a tabela no total do acervo.
    sv = vis[vis.vista == 0]
    n0, nd0 = len(sv), int((~sv.ir).sum())
    soma += n0
    R["n_grav_sem_vista"] = n0; T["n_grav_sem_vista"] = num(n0)
    if n0:
        quando = []
        for _, g in sv.groupby(sv.inicio.dt.to_period("M")):
            d0 = g.inicio.min()
            if g.inicio.dt.normalize().nunique() == 1:       # um dia só: a data, com "night of" se tudo à noite
                noite = "night of " if (~g.inicio.dt.hour.between(6, 17)).all() else ""
                quando.append(f"{noite}{d0.day} {MESES_EN[d0.month - 1]} {d0.year}")
            else:
                quando.append(f"{MESES_EN[d0.month - 1]} {d0.year}")
        linhas.append(f"| – | outside the framing periods | {n0:,} ({nd0:,}) | camera in infrared "
                      f"({'; '.join(quando)}) | no |")
        if nd0 or (sv.vista_periodo != 0).any():
            print("AVISO: a vista 0 tem gravações diurnas ou dentro de um período; rever a última linha da "
                  "Tabela S1 e o S1 do material suplementar")
    fecha = f" Rows add up to the {num(R['n_gravacoes'])} recordings of the archive." if soma == R["n_gravacoes"] else ""
    if not fecha:
        print(f"AVISO: as linhas da Tabela S1 somam {soma:,} gravações, e o inventário tem {R['n_gravacoes']:,}")
    T["TABLE_VISTAS"] = ("Table: Camera framings identified in the archive. Recordings are 30-min files; daytime "
                         "recordings are those whose first frame is in colour mode." + fecha + " {#tab:vistas}\n\n"
                         + "\n".join(linhas))
    # --- dataset ---
    ds = util.ler_json(SAI / "dataset_resumo.json")
    R["dataset"] = ds
    T["n_img"] = num(ds["n_imagens"]); T["n_inst"] = num(ds["n_instancias"]); T["n_videos"] = str(ds["n_videos"])
    T["n_orig"] = num(ds["originais_recuperados"]); T["frac_orig"] = pct(ds["frac_originais"])
    T["vaz_val"] = pct(ds["vazamento_roboflow_5s"]["valid"]); T["vaz_test"] = pct(ds["vazamento_roboflow_5s"]["test"])
    tam = pd.read_csv(SAI / "tabelas" / "dataset_tamanhos.csv").set_index("classe")
    for cl, ap in (("plastic", "plastic"), ("non-plastic", "nonplastic"), ("unidentified", "unid")):
        T[f"lado_{ap}"] = f"{tam.loc[cl, '50%']:.0f}"
        T[f"frac_{ap}_32"] = pct(tam.loc[cl, "frac_menor_32px"], 0)
    tab = pd.read_csv(SAI / "tabelas" / "dataset_divisoes.csv")
    nomes = {"video": "Video-level", "temporal": "Temporal", "roboflow": "Original (frame-level)"}
    ordem = {"train": 0, "val": 1, "valid": 1, "test": 2}
    linhas = ["| Split | Subset | Images | Videos | Plastic | Non-plastic | Unidentified |", "|---|---|---|---|---|---|---|"]
    for div in ("video", "temporal", "roboflow"):
        sub = tab[tab.divisao == div].assign(o=lambda x: x.subconjunto.map(ordem)).sort_values("o")
        for _, r in sub.iterrows():
            linhas.append(f"| {nomes[div]} | {r.subconjunto.replace('valid', 'val')} | {r.imagens:,} | {r.videos} | "
                          f"{r.plastic:,} | {r['non-plastic']:,} | {r.unidentified:,} |")
    T["TABLE_DATASET"] = ("Table: Annotated dataset and its splits. In the leakage-free splits no source video contributes "
                          "to more than one subset; the original split assigned frames at random. {#tab:dataset}\n\n"
                          + "\n".join(linhas))
    # --- parâmetros ---
    vr = SAI / "velocidades_reais.json"
    if vr.exists():
        v = util.ler_json(vr)
        R["velocidades"] = v
        T["vel_media_px"] = f"{v['vel_media']:.0f}"; T["tam_mediana_px"] = f"{v['tam_mediana']:.0f}"
        T["vel_p90_px"] = f"{v['vel_p90']:.0f}"
    T["sigma_acel"] = "6"; T["sigma_v0"] = "25"
    # --- validação com as anotações humanas do PROSHEA (07b) e ajuste do rastreador (07c) ---
    aj = SAI / "tabelas" / "ajuste_rastreador_trajetorias_treino.csv"
    if aj.exists():
        a_ = pd.read_csv(aj)
        velho = a_[(a_.sigma_acel == 1.0) & (a_.sigma_v0 == 12.0) & a_.desvio_max_rel.isna()].iloc[0]
        novo = a_[a_.escolhido].iloc[0]
        sem_teto = a_[(a_.sigma_acel == novo.sigma_acel) & (a_.sigma_v0 == novo.sigma_v0) & a_.desvio_max_rel.isna()].iloc[0]
        for p in (1, 2, 3, 5):
            T[f"aj_rev_velho_p{p}"] = f"{velho[f'rev{p}']:.2f}"; T[f"aj_rev_novo_p{p}"] = f"{novo[f'rev{p}']:.2f}"
            T[f"aj_rev_semteto_p{p}"] = f"{sem_teto[f'rev{p}']:.2f}"
        T["aj_f1_velho"] = f"{velho.f1_medio_1a3s:.2f}"; T["aj_f1_novo"] = f"{novo.f1_medio_1a3s:.2f}"
        T["aj_f1_semteto"] = f"{sem_teto.f1_medio_1a3s:.2f}"
        T["aj_n_ref"] = str(int(novo.n_cruzamentos_ref))
    vr = SAI / "tabelas" / "validacao_anotacoes_referencia.csv"
    if vr.exists():
        r_ = pd.read_csv(vr)
        T["va_n_videos"] = str(len(r_))
        for dv, ap in (("test", "teste"), ("val", "val"), ("train", "treino")):
            s_ = r_[r_.divisao == dv]
            T[f"va_videos_{ap}"] = str(len(s_)); T[f"va_cruz_{ap}"] = str(int(s_.cruzamentos_ref.sum()))
            T[f"va_traj_{ap}"] = str(int(s_.trajetorias.sum())); T[f"va_amb_{ap}"] = str(int(s_.associacoes_ambiguas.sum()))
        fora = r_[r_.divisao != "train"]
        T["va_cruz_fora"] = str(int(fora.cruzamentos_ref.sum())); T["va_videos_fora"] = str(len(fora))
        T["va_amb_fora"] = str(int(fora.associacoes_ambiguas.sum()))
    vt = SAI / "tabelas" / "validacao_anotacoes_rastreador.csv"
    if vt.exists():
        t_ = pd.read_csv(vt)
        t_ = t_[t_.costura & t_.conjunto.str.startswith("avaliacao")]
        apel = {"deriva": "der", "kalman_sem_deriva": "kal", "iou_sort": "iou", "bytetrack": "bt", "centroide": "cen"}
        for r in t_.itertuples():
            T[f"va_rt_{apel[r.rastreador]}_p{r.passo_s}"] = f"{r.revocacao:.2f}"
            if r.rastreador == "deriva":
                T[f"va_rt_der_p{r.passo_s}_ic"] = f"{r.revocacao_ic_inf:.2f}–{r.revocacao_ic_sup:.2f}"
    vc = SAI / "tabelas" / "validacao_anotacoes_contador.csv"
    if vc.exists():
        c_ = pd.read_csv(vc)
        c_ = c_[c_.costura]
        for dv, ap in (("teste+validacao", "tv"), ("test", "te")):
            for r in c_[(c_.divisao == dv) & (c_.rastreador == "deriva")].itertuples():
                k = f"va_ct_{ap}_p{r.passo_s}"
                T[f"{k}_prec"] = f"{r.precisao:.2f}"; T[f"{k}_rev"] = f"{r.revocacao:.2f}"
                T[f"{k}_prec_ic"] = f"{r.precisao_ic_inf:.2f}–{r.precisao_ic_sup:.2f}"
                T[f"{k}_rev_ic"] = f"{r.revocacao_ic_inf:.2f}–{r.revocacao_ic_sup:.2f}"
                T[f"{k}_erro"] = pct(r.erro_contagem_rel, 0).replace("-", "−")
                T[f"{k}_n_auto"] = str(int(r.n_auto)); T[f"{k}_vp"] = str(int(r.vp)); T[f"{k}_nref"] = str(int(r.n_ref))
        for r in c_[(c_.divisao == "teste+validacao") & (c_.passo_s == 2)].itertuples():
            T[f"va_ct_tv_p2_rev_{r.rastreador}"] = f"{r.revocacao:.2f}"
        if vt.exists():
            nomes_r = {"deriva": "Kalman–Mahalanobis + drift prior (this study)", "kalman_sem_deriva": "Kalman–Mahalanobis, no prior",
                       "centroide": "Nearest centroid", "iou_sort": "SORT (IoU)", "bytetrack": "ByteTrack (default)"}
            def f2(x):
                return "—" if pd.isna(x) else f"{x:.2f}"
            linhas = ["| Tracker | Human boxes, 1 s | 2 s | 3 s | 5 s | Detections, 2 s: precision | recall |",
                      "|---|---|---|---|---|---|---|"]
            for rn in ("deriva", "kalman_sem_deriva", "centroide", "iou_sort", "bytetrack"):
                h = t_[t_.rastreador == rn].set_index("passo_s").revocacao
                d2 = c_[(c_.divisao == "teste+validacao") & (c_.passo_s == 2) & (c_.rastreador == rn)]
                linhas.append(f"| {nomes_r[rn]} | " + " | ".join(f2(h.get(p)) for p in (1, 2, 3, 5)) +
                              f" | {f2(d2.precisao.iat[0]) if len(d2) else '—'} | {f2(d2.revocacao.iat[0]) if len(d2) else '—'} |")
            T["TABLE_VALIDACAO"] = (
                "Table: Recall of line crossings on the test and validation videos (" + T.get("va_cruz_fora", "?") +
                " reference crossings derived from the human annotations), with the human boxes given to the tracker "
                "at 1–5 s intervals and with the detector at the 2-s interval used for the archive (" +
                T.get("va_ct_tv_p2_nref", "?") + " reference crossings: one validation video, recorded at dusk, falls "
                "outside the daylight hours processed by the pipeline); tracklet stitching on. {#tab:validacao}\n\n" +
                "\n".join(linhas))
            T["va_rt_der_prec_min"] = f"{t_[t_.rastreador == 'deriva'].precisao.min():.2f}"
            T["va_rt_der_prec_frase"] = ("and it produced no false crossings at any interval"
                                         if T["va_rt_der_prec_min"] == "1.00"
                                         else f"with a precision of at least {T['va_rt_der_prec_min']}")
    T["epocas"] = "60"
    sint = SAI / "sintetico_resumo.json"
    if sint.exists():
        s = util.ler_json(sint)
        T["n_corridas_sint"] = num(s["n_corridas"])         # realizações de cenário (cada uma avaliada com 10 rastreadores)
        R["sintetico"] = s
        d = pd.read_csv(SAI / "tabelas" / "sintetico_resultados.csv")
        A = d[d.grade == "A"]

        def m(rastr, dt, vel, cost=True, col="revocacao", grade=A):
            x = grade[(grade.rastreador == rastr) & (grade.dt == dt) & (grade.vel == vel) & (grade.costura == cost)][col]
            return float(x.mean())
        apelido = {"deriva": "der", "kalman_sem_deriva": "kal", "iou_sort": "iou", "bytetrack": "bt", "centroide": "cen"}
        for r, a in apelido.items():
            for dt in (1, 2, 3, 5, 10):
                T[f"sint_rec_{a}_dt{dt}"] = f"{m(r, dt, 25.0):.2f}"
                T[f"sint_prec_{a}_dt{dt}"] = f"{m(r, dt, 25.0, col='precisao'):.2f}"
            for v in (10, 25, 50, 100):
                T[f"sint_rec_{a}_v{v}_dt2"] = f"{m(r, 2, float(v)):.2f}"
        ganho = (A[A.costura].groupby(["rastreador", "dt", "vel", "semente"]).revocacao.mean()
                 - A[~A.costura].groupby(["rastreador", "dt", "vel", "semente"]).revocacao.mean())
        T["sint_ganho_costura_max"] = f"{ganho.groupby(['rastreador', 'dt']).mean().max():.2f}"
        B = d[(d.grade == "B") & d.costura & (d.dt == 2)]
        for r, a in apelido.items():
            g = B[B.rastreador == r].groupby("revocacao_det").revocacao.mean()
            T[f"sint_rec_{a}_det060"] = f"{g.get(0.6, np.nan):.2f}"
        D = d[(d.grade == "D") & d.costura & (d.dt == 2)]
        g = D[D.rastreador == "deriva"].groupby("fp_por_quadro").precisao.mean()
        T["sint_prec_der_fp2"] = f"{g.get(2.0, np.nan):.2f}"
    # --- detecção (03_avaliar_detectores.py) ---
    dm = SAI / "tabelas" / "deteccao_metricas.csv"
    if dm.exists():
        m = pd.read_csv(dm)
        p = m[(m.modelo == "yolo11n_640_por_video") & (m.divisao_teste == "por_video")]
        for cl, ap in (("todas", "3cl"), ("plastic", "plastic"), ("non-plastic", "nonplastic"), ("unidentified", "unid")):
            r = p[(p.classe == cl) & ~p.classe_unica]
            if len(r):
                for col, nome in (("P", "p"), ("R", "r"), ("mAP50", "map50"), ("mAP50_95", "map5095")):
                    T[f"det_{nome}_{ap}"] = f"{r[col].iat[0]:.2f}"
        r = p[p.classe_unica & (p.classe == "todas")]
        if len(r):
            for col, nome in (("P", "p"), ("R", "r"), ("mAP50", "map50"), ("mAP50_95", "map5095")):
                T[f"det_{nome}_1cl"] = f"{r[col].iat[0]:.2f}"
        # ordem da tabela de modelos: por geração
        nomes_m = {"yolov5nu_640_por_video": "YOLOv5n (anchor-free)", "yolov8n_640_por_video": "YOLOv8n",
                   "yolov10n_640_por_video": "YOLOv10n", "yolo11n_640_por_video": "YOLO11n",
                   "yolo11n_960_por_video": "YOLO11n", "yolo11n_640_por_video_ext": "YOLO11n, external pre-training",
                   "yolo11s_640_por_video": "YOLO11s", "yolo12n_640_por_video": "YOLO12n",
                   "yolo26n_640_por_video": "YOLO26n", "yolo26s_640_por_video": "YOLO26s",
                   "yolo11n_640_roboflow_por_quadro": "YOLO11n", "yolo11n_640_temporal": "YOLO11n"}
        RB, PV, TP, EX = ("yolo11n_640_roboflow_por_quadro", "yolo11n_640_por_video", "yolo11n_640_temporal",
                          "yolo11n_640_por_video_ext")

        def met(modelo, teste, unica, classe="todas", col="mAP50"):
            r = m[(m.modelo == modelo) & (m.divisao_teste == teste) & (m.classe_unica == unica) & (m.classe == classe)]
            return r[col].iat[0] if len(r) else np.nan

        # vazamento: modelo por quadro no próprio teste x principal no teste por vídeo; e os dois nas mesmas imagens
        limpo = config.TRABALHO / "dataset_proshea" / "teste_por_video_sem_fundos" / "test" / "images"
        if limpo.exists():
            T["n_teste_limpo"] = num(sum(1 for _ in limpo.iterdir()))
        comum = config.TRABALHO / "dataset_proshea" / "teste_comum_quadro_video" / "test"
        if (comum / "labels").exists():
            T["vaz_par_n_img"] = str(sum(1 for _ in (comum / "images").iterdir()))
            T["vaz_par_n_cx"] = str(sum(len([l for l in f.read_text().splitlines() if l.strip()])
                                        for f in (comum / "labels").glob("*.txt")))
        for unica, ap in ((False, "3cl"), (True, "1cl")):
            for col, nm in (("mAP50", "map50"), ("mAP50_95", "map5095"), ("P", "p"), ("R", "r")):
                x = met(RB, "roboflow_por_quadro", unica, col=col)
                if pd.notna(x):
                    T[f"vaz_{nm}_{ap}_proprio"] = f"{x:.2f}"
                a, b = met(RB, "comum_quadro_video", unica, col=col), met(PV, "comum_quadro_video", unica, col=col)
                if pd.notna(a) and pd.notna(b):
                    T[f"vaz_par_{nm}_{ap}_quadro"] = f"{a:.2f}"; T[f"vaz_par_{nm}_{ap}_video"] = f"{b:.2f}"
            for cl, apc in (("plastic", "plastic"), ("non-plastic", "nonplastic"), ("unidentified", "unid")):
                x = met(RB, "roboflow_por_quadro", False, cl)
                if pd.notna(x):
                    T[f"vaz_map50_{apc}_proprio"] = f"{x:.2f}"
            for mod, ap2, teste in ((TP, "tmp", "temporal"), (EX, "ext", "por_video"),
                                    (EX, "ext_limpo", "por_video_sem_fundos"), (PV, "det_limpo", "por_video_sem_fundos")):
                for col, nm in (("mAP50", "map50"), ("mAP50_95", "map5095"), ("P", "p"), ("R", "r")):
                    x = met(mod, teste, unica, col=col)
                    if pd.notna(x):
                        T[f"{ap2}_{nm}_{ap}"] = f"{x:.2f}"
        div = {"por_video": "video-level", "roboflow_por_quadro": "original (frame-level)", "temporal": "temporal",
               "comum_quadro_video": f"shared ({T.get('vaz_par_n_img', '?')} images)"}
        linhas = ["| Training split | Test split | Classes | P | R | mAP50 | mAP50–95 |", "|---|---|---|---|---|---|---|"]
        sel = m[m.modelo.isin([PV, RB, TP]) & m.divisao_teste.isin(list(div))]
        sel = sel[(sel.modelo == PV) & (sel.divisao_teste == "por_video") | (sel.classe == "todas")]
        ordem = {(PV, "por_video"): 0, (RB, "roboflow_por_quadro"): 1, (RB, "comum_quadro_video"): 2,
                 (PV, "comum_quadro_video"): 3, (TP, "temporal"): 4}
        sel = sel.assign(o=[ordem.get((a, b), 9) for a, b in zip(sel.modelo, sel.divisao_teste)]).sort_values(
            ["o", "classe_unica"], kind="stable")
        for r in sel.itertuples():
            cl = "single *litter* class" if r.classe_unica else ("all three" if r.classe == "todas" else f"*{r.classe}*")
            linhas.append(f"| {div[r.divisao_treino]} | {div[r.divisao_teste]} | {cl} | "
                          f"{r.P:.2f} | {r.R:.2f} | {r.mAP50:.2f} | {r.mAP50_95:.2f} |")
        T["TABLE_DETECCAO"] = (
            "Table: Detection metrics of YOLO11n (640 px) on the test subsets. *Shared* are the test images common to "
            "the original and video-level splits, on which both models can be compared. P and R at the confidence that "
            "maximises F1 (Ultralytics); mAP over IoU 0.5 (mAP50) and 0.5–0.95. {#tab:deteccao}\n\n" + "\n".join(linhas))
        # comparação de modelos no mesmo teste sem vazamento (divisão por vídeo)
        vids = m[(m.divisao_treino == "por_video") & (m.divisao_teste == "por_video")]
        modelos = [n for n in nomes_m if n in set(vids.modelo)]
        T["mod_n"] = str(len(modelos))
        if len(modelos) > 1:
            linhas = ["| Model | Input (px) | mAP50, three classes | mAP50–95, three classes | mAP50, *plastic* | "
                      "mAP50, single class | P, single class | R, single class |", "|---|---|---|---|---|---|---|---|"]
            for n in modelos:
                v = vids[vids.modelo == n]
                linhas.append(f"| {nomes_m[n]} | {int(v.imgsz.iat[0])} | {met(n, 'por_video', False):.2f} | "
                              f"{met(n, 'por_video', False, col='mAP50_95'):.2f} | "
                              f"{met(n, 'por_video', False, 'plastic'):.2f} | {met(n, 'por_video', True):.2f} | "
                              f"{met(n, 'por_video', True, col='P'):.2f} | {met(n, 'por_video', True, col='R'):.2f} |")
            T["TABLE_MODELOS"] = (
                "Table: Detectors trained and tested on the video-level split ({{n_teste_img}} test images). P and R at "
                "the confidence that maximises F1. {#tab:modelos}\n\n" + "\n".join(linhas))
            m3 = {n: met(n, "por_video", False) for n in modelos}
            m1 = {n: met(n, "por_video", True) for n in modelos}
            T["mod_map50_3cl_min"] = f"{min(m3.values()):.2f}"; T["mod_map50_3cl_max"] = f"{max(m3.values()):.2f}"
            T["mod_map50_1cl_min"] = f"{min(m1.values()):.2f}"; T["mod_map50_1cl_max"] = f"{max(m1.values()):.2f}"
            def melhores(d):
                """Modelos empatados no máximo com 2 casas (0,864 e 0,862 saem os dois como 0,86)."""
                topo = max(round(v, 2) for v in d.values())
                ns = [nomes_m[n] + (" at 960 px" if "960" in n else "") for n in d if round(d[n], 2) == topo]
                return ns[0] if len(ns) == 1 else ", ".join(ns[:-1]) + " and " + ns[-1]
            T["mod_melhor_3cl"] = melhores(m3); T["mod_melhor_1cl"] = melhores(m1)
            n = "yolo11n_960_por_video"                  # efeito da entrada maior (itens pequenos)
            if n in modelos:
                T["m960_map50_3cl"] = f"{met(n, 'por_video', False):.2f}"
                T["m960_map5095_3cl"] = f"{met(n, 'por_video', False, col='mAP50_95'):.2f}"
                T["m960_map50_1cl"] = f"{met(n, 'por_video', True):.2f}"
                T["m960_p_1cl"] = f"{met(n, 'por_video', True, col='P'):.2f}"
                T["m960_r_1cl"] = f"{met(n, 'por_video', True, col='R'):.2f}"
    dt = SAI / "tabelas" / "deteccao_por_tamanho.csv"
    if dt.exists():
        t = pd.read_csv(dt)
        for mod, ap in (("yolo11n_640_por_video", "det"), ("yolo11n_640_roboflow_por_quadro", "vaz")):
            tt = t[t.modelo == mod]
            if len(tt):
                T[f"{ap}_n_gt_lt32"] = str(int(tt[tt.faixa_px == "0-32"].n_gt.sum()))
                T[f"{ap}_n_gt_total"] = str(int(tt.n_gt.sum()))
        t = t[t.modelo == "yolo11n_640_por_video"].set_index("faixa_px")
        for faixa, ap in (("32-64", "32_64"), ("64-128", "64_128"), ("128-inf", "128")):
            if faixa in t.index:
                T[f"det_rec_{ap}"] = f"{t.loc[faixa, 'revocacao']:.2f}"
                T[f"det_prec_{ap}"] = f"{t.loc[faixa, 'precisao']:.2f}" if pd.notna(t.loc[faixa, "precisao"]) else "—"
                T[f"det_n_gt_{ap}"] = str(int(t.loc[faixa, "n_gt"]))
    rc = config.TRABALHO / "treinos" / "yolo11n_640_por_video" / "results.csv"
    if rc.exists():
        h = pd.read_csv(rc); h.columns = [c.strip() for c in h.columns]
        b = h.loc[h["metrics/mAP50(B)"].idxmax()]
        T["epocas_treino"] = str(int(h.epoch.max())); T["epoca_melhor"] = str(int(b.epoch))
        T["val_map50_melhor"] = f"{b['metrics/mAP50(B)']:.2f}"
    tab = pd.read_csv(SAI / "tabelas" / "dataset_divisoes.csv")
    te = tab[(tab.divisao == "video") & (tab.subconjunto == "test")]
    if len(te):
        T["n_teste_img"] = num(int(te.imagens.iat[0]))
        T["n_teste_inst"] = num(int(te[["plastic", "non-plastic", "unidentified"]].sum(axis=1).iat[0]))
    # --- conjunto externo do pré-treino (02b_preparar_externos.py) ---
    ext = config.TRABALHO / "dataset_proshea" / "externo"
    if (ext / "train" / "images").exists():
        def n_img(pasta):   # o cache "disk" do Ultralytics grava um .npy ao lado de cada imagem
            return sum(1 for f in pasta.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
        T["ext_n_treino"] = num(n_img(ext / "train" / "images")); T["ext_n_val"] = num(n_img(ext / "val" / "images"))
    # --- desempenho (09_desempenho.py) ---
    de = SAI / "desempenho.json"
    if de.exists():
        e = util.ler_json(de)
        T["des_n"] = num(e["n_gravacoes"]); T["des_qps_decod"] = f"{e['decod_quadros_por_s']:.0f}"
        T["des_ms_det"] = f"{e['ms_por_quadro_det_igpu']:.0f}"; T["des_min_cache"] = f"{e['min_cache_por_hora_video']:.1f}"
        T["des_min_det"] = f"{e['min_det_por_hora_video']:.1f}"; T["des_frac_fluxo"] = pct(e["frac_tempo_fluxo"], 0)
        # com 3 processos de decodificação e a detecção na iGPU em paralelo, o gargalo é a etapa mais lenta
        gargalo = max(e["min_cache_por_hora_video"] / 3, e["min_det_por_hora_video"])
        T["des_x_tempo_real"] = f"{60 / gargalo:.0f}"
        T["DISC_DESEMPENHO"] = f"about {60 / gargalo:.0f} times faster than real time on a laptop without a discrete GPU"
    sentido_no_acervo(T)
    material_suplementar(T)
    tr = config.DADOS / "validacao_contagem" / "trechos.csv"
    if tr.exists():
        T["n_trechos"] = str(len(pd.read_csv(tr)))
    tt = config.DADOS / "anotacoes" / "teste_temporal_lista.csv"
    if tt.exists():
        T["n_teste_temporal"] = num(len(pd.read_csv(tt)))
    util.salvar_json(R, SAI / "resultados_artigo1.json")
    util.salvar_json(T, SAI / "resultados_artigo1_texto.json")
    print(f"{len(T)} chaves de texto")


if __name__ == "__main__":
    main()
