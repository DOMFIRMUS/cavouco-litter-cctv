"""Fracao das arvores (WorldCover 2021) da bacia que caem no campus da UFPE (OSM way 476130207).
Uso: python -I -B arvores_campus.py <wc.tif> <ufpe_overpass.json> <bacia.geojson> <saida.json>"""
import sys, json, numpy as np, rasterio
from rasterio.features import rasterize
from shapely.geometry import shape, Polygon, mapping
from shapely.ops import transform
from pyproj import Transformer
wc, uj, bj, out = sys.argv[1:]
t = Transformer.from_crs(4326, 31985, always_xy=True).transform
u = [e for e in json.load(open(uj, encoding='utf-8'))['elements'] if e['id'] == 476130207][0]
campus = Polygon([(p['lon'], p['lat']) for p in u['geometry']])
res = {"campus_area_km2": round(transform(t, campus).area / 1e6, 3)}
with rasterio.open(wc) as s:
    a = s.read(1); T = s.transform
    mc = rasterize([mapping(campus)], out_shape=a.shape, transform=T).astype(bool)
    for f in json.load(open(bj, encoding='utf-8'))['features']:
        g = shape(f['geometry']); nm = f['properties']['cenario']
        mb = rasterize([mapping(g)], out_shape=a.shape, transform=T).astype(bool)
        tree_b = (a == 10) & mb; tree_bc = tree_b & mc
        res[nm] = {"campus_dentro_bacia_km2": round(transform(t, campus.intersection(g)).area / 1e6, 3),
                   "fracao_campus_dentro_bacia": round(campus.intersection(g).area / campus.area, 3),
                   "fracao_bacia_que_e_campus": round(campus.intersection(g).area / g.area, 3),
                   "fracao_arvores_da_bacia_no_campus": round(tree_bc.sum() / tree_b.sum(), 3),
                   "arvores_no_campus_pct_do_campus_na_bacia": round(100 * tree_bc.sum() / (mb & mc).sum(), 1),
                   "arvores_fora_campus_pct_da_area_fora": round(100 * (tree_b & ~mc).sum() / (mb & ~mc).sum(), 1),
                   "construido_fora_campus_pct": round(100 * ((a == 50) & mb & ~mc).sum() / (mb & ~mc).sum(), 1)}
json.dump(res, open(out, 'w', encoding='utf-8'), indent=1); print(json.dumps(res, indent=1))
