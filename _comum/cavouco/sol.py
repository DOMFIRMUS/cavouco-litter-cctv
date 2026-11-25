"""Nascer e pôr do sol (algoritmo da NOAA, precisão de ~1 min), sem dependências."""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta

from . import config


def nascer_por(dia: date, lat: float = config.LATITUDE, lon: float = config.LONGITUDE,
               utc_offset_h: float = -3.0, zenite: float = 90.833) -> tuple[datetime, datetime]:
    """Horas locais de nascer e pôr do sol (zênite 90,833° = borda superior com refração)."""
    n = dia.timetuple().tm_yday
    g = 2 * math.pi / 365 * (n - 1)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                    - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    la = math.radians(lat)
    ha = math.degrees(math.acos(math.cos(math.radians(zenite)) / (math.cos(la) * math.cos(decl))
                                - math.tan(la) * math.tan(decl)))
    nascer_min = 720 - 4 * (lon + ha) - eqt + utc_offset_h * 60
    por_min = 720 - 4 * (lon - ha) - eqt + utc_offset_h * 60
    base = datetime(dia.year, dia.month, dia.day)
    return base + timedelta(minutes=nascer_min), base + timedelta(minutes=por_min)


def e_dia(instante: datetime, margem_min: float = 20.0) -> bool:
    """Verdadeiro entre nascer + margem e pôr − margem."""
    na, po = nascer_por(instante.date())
    return na + timedelta(minutes=margem_min) <= instante <= po - timedelta(minutes=margem_min)
