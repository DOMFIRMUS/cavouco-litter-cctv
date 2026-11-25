"""Estilo das figuras dos dois artigos (o mesmo do projeto 08, para unidade visual do grupo).

Paleta categórica em ordem fixa (azul, laranja, verde-água, amarelo, magenta,
verde, violeta, vermelho), nunca reciclada; rampa sequencial azul; grade e
eixos discretos; textos em cor de tinta, nunca na cor da série. Larguras na
grade Elsevier: 90 mm (uma coluna), 140 mm (1,5 coluna), 190 mm (largura toda).
Figuras gravadas em PDF vetorial + PNG 600 dpi com o mesmo nome-base.

Author: Jean Firmino Cardoso (jean.firmino@ufpe.br) - PROSHEA / Canal do Cavouco
License: MIT
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
       "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
DIVERGENTE = ("#2a78d6", "#f0efec", "#e34948")
TINTA = "#0b0b0b"
TINTA2 = "#52514e"
APAGADO = "#898781"
GRADE = "#e1e0d9"
EIXO = "#c3c2b7"
MM = 1 / 25.4
LARGURA = {"uma": 90 * MM, "meia": 140 * MM, "toda": 190 * MM}
# cores fixas por classe do detector e por sentido
COR_CLASSE = {"non-plastic": SERIES[3], "plastic": SERIES[0], "unidentified": SERIES[6]}
COR_SENTIDO = {"jusante": SERIES[0], "montante": SERIES[1]}


def configurar():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": EIXO, "axes.linewidth": 0.6, "axes.labelcolor": TINTA2,
        "axes.titlecolor": TINTA, "text.color": TINTA,
        "xtick.color": APAGADO, "ytick.color": APAGADO, "xtick.labelcolor": TINTA2, "ytick.labelcolor": TINTA2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": plt.cycler(color=SERIES),
        "lines.linewidth": 1.2, "lines.markersize": 4,
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def rotulo_painel(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, ha="right", va="bottom", fontsize=9, fontweight="bold", color=TINTA)


def salvar(fig, caminho, png=True):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho.with_suffix(".pdf"))
    if png:
        fig.savefig(caminho.with_suffix(".png"), dpi=600)
    plt.close(fig)
