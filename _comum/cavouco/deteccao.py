"""Detector YOLO executado com OpenVINO (CPU ou iGPU Intel).

O processamento do acervo usa o modelo exportado para OpenVINO com entrada
retangular estática (ex.: 384x640 para quadros 16:9 redimensionados a 640 de
largura), o que evita gastar cálculo com faixas de preenchimento. Pré e
pós-processamento (letterbox, decodificação da saída YOLOv8/YOLO11 e NMS)
são feitos aqui, sem a camada de inferência do Ultralytics, para controlar
lotes e requisições assíncronas na iGPU.

Saída de ``detectar``: array (N, 6) com x1, y1, x2, y2 (pixels do quadro
original), confiança e classe.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def exportar_openvino(pesos: str | Path, altura: int, largura: int, destino: str | Path | None = None,
                      lote: int = 1) -> Path:
    """Exporta pesos .pt do Ultralytics para OpenVINO com entrada (altura, largura)."""
    import shutil
    from ultralytics import YOLO
    pesos = Path(pesos)
    destino = Path(destino) if destino else pesos.with_name(f"{pesos.stem}_{altura}x{largura}_b{lote}_openvino_model")
    if destino.exists():
        return destino
    p = YOLO(str(pesos)).export(format="openvino", imgsz=(altura, largura), batch=lote, dynamic=False, verbose=False)
    shutil.move(p, destino)
    return destino


class DetectorOV:
    """Detector OpenVINO. O pré-processamento (BGR uint8 NHWC -> RGB float NCHW / 255)
    é embutido no grafo e roda no dispositivo, poupando a CPU."""

    def __init__(self, modelo_dir: str | Path, dispositivo: str = "GPU", conf_min: float = 0.10,
                 iou_nms: float = 0.5, agnostico: bool = False):
        import openvino as ov
        from openvino.preprocess import ColorFormat, PrePostProcessor
        modelo_dir = Path(modelo_dir)
        xml = next(modelo_dir.glob("*.xml"))
        core = ov.Core()
        if dispositivo.upper().startswith("GPU"):
            core.set_property("GPU", {"PERFORMANCE_HINT": "THROUGHPUT"})
        m = core.read_model(str(xml))
        self.lote, _, self.h, self.w = (int(s) for s in m.input(0).shape)
        ppp = PrePostProcessor(m)
        ppp.input().tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")).set_color_format(ColorFormat.BGR)
        ppp.input().model().set_layout(ov.Layout("NCHW"))
        ppp.input().preprocess().convert_element_type(ov.Type.f32).convert_color(ColorFormat.RGB).scale(255.0)
        self.modelo = core.compile_model(ppp.build(), dispositivo.upper())
        self.conf_min, self.iou_nms, self.agnostico = conf_min, iou_nms, agnostico
        self.req = self.modelo.create_infer_request()
        meta = modelo_dir / "metadata.yaml"
        self.nomes = None
        if meta.exists():
            import yaml
            self.nomes = yaml.safe_load(meta.read_text(encoding="utf-8")).get("names")

    # --- pré-processamento ------------------------------------------------
    def tamanho_conteudo(self, largura: int, altura: int) -> tuple[int, int]:
        """Tamanho (l, a) a que um quadro largura x altura é reduzido antes do preenchimento."""
        r = min(self.h / altura, self.w / largura)
        return int(round(largura * r)), int(round(altura * r))

    def _letterbox(self, img: np.ndarray):
        h0, w0 = img.shape[:2]
        r = min(self.h / h0, self.w / w0)
        nh, nw = int(round(h0 * r)), int(round(w0 * r))
        im = img if (nh, nw) == (h0, w0) else cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        top, left = (self.h - nh) // 2, (self.w - nw) // 2
        canvas = np.full((self.h, self.w, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = im
        return canvas, r, left, top

    def _tensor(self, imgs):
        lb = [self._letterbox(i) for i in imgs]
        x = np.stack([c for c, *_ in lb])
        if x.shape[0] < self.lote:  # completa o lote estático
            x = np.concatenate([x, np.zeros((self.lote - x.shape[0], *x.shape[1:]), np.uint8)])
        return np.ascontiguousarray(x), [(r, l, t) for _, r, l, t in lb]

    # --- pós-processamento -----------------------------------------------
    def _decodificar(self, saida: np.ndarray, r: float, l: int, t: int, shape0) -> np.ndarray:
        if saida.ndim == 2 and saida.shape[1] == 6 and saida.shape[0] > saida.shape[1]:
            return self._decodificar_e2e(saida, r, l, t, shape0)
        p = saida.T                                   # (N, 4 + nc)
        cls_scores = p[:, 4:]
        cls = cls_scores.argmax(1)
        conf = cls_scores[np.arange(len(p)), cls]
        m = conf >= self.conf_min
        if not m.any():
            return np.zeros((0, 6), np.float32)
        p, cls, conf = p[m], cls[m], conf[m]
        cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        x1 = (cx - w / 2 - l) / r; y1 = (cy - h / 2 - t) / r
        x2 = (cx + w / 2 - l) / r; y2 = (cy + h / 2 - t) / r
        H0, W0 = shape0
        x1, x2 = np.clip(x1, 0, W0), np.clip(x2, 0, W0)
        y1, y2 = np.clip(y1, 0, H0), np.clip(y2, 0, H0)
        caixas = np.stack([x1, y1, x2 - x1, y2 - y1], 1)
        if self.agnostico:
            idx = cv2.dnn.NMSBoxes(caixas.tolist(), conf.tolist(), self.conf_min, self.iou_nms)
        else:
            idx = cv2.dnn.NMSBoxesBatched(caixas.tolist(), conf.tolist(), cls.tolist(), self.conf_min, self.iou_nms)
        idx = np.array(idx).reshape(-1)
        out = np.stack([x1, y1, x2, y2, conf, cls.astype(np.float32)], 1)[idx]
        return out.astype(np.float32)

    def _decodificar_e2e(self, saida, r, l, t, shape0) -> np.ndarray:
        """Saída fim-a-fim sem NMS (YOLO26): (N, 6) = x1, y1, x2, y2, conf, classe no espaço do letterbox."""
        s = saida[saida[:, 4] >= self.conf_min]
        H0, W0 = shape0
        x1 = np.clip((s[:, 0] - l) / r, 0, W0); x2 = np.clip((s[:, 2] - l) / r, 0, W0)
        y1 = np.clip((s[:, 1] - t) / r, 0, H0); y2 = np.clip((s[:, 3] - t) / r, 0, H0)
        return np.stack([x1, y1, x2, y2, s[:, 4], s[:, 5]], 1).astype(np.float32)

    def detectar(self, imgs: list[np.ndarray], escala_saida: float = 1.0,
                 shape_saida: tuple[int, int] | None = None) -> list[np.ndarray]:
        """Detecta em imagens BGR (qualquer resolução).

        Se as imagens já vierem reduzidas (ex.: 640x360 de um quadro 1920x1080),
        ``escala_saida`` (ex.: 3.0) leva as caixas de volta à resolução original.
        """
        res = []
        for i in range(0, len(imgs), self.lote):
            parte = imgs[i:i + self.lote]
            x, params = self._tensor(parte)
            y = self.req.infer({0: x})[self.modelo.output(0)]
            for j, (img, (r, l, t)) in enumerate(zip(parte, params)):
                d = self._decodificar(y[j], r, l, t, img.shape[:2])
                if escala_saida != 1.0:
                    d[:, :4] *= escala_saida
                res.append(d)
        return res
