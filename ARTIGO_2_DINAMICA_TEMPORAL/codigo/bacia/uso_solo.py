"""Fracoes de uso/cobertura (ESA WorldCover 2021 v200, 10 m) nos poligonos da bacia."""
import sys, json, numpy as np, rasterio
from rasterio.mask import mask
from shapely.geometry import shape, mapping
wc_p, out_p, *polys = sys.argv[1:]
LEG = {10: 'Tree cover', 20: 'Shrubland', 30: 'Grassland', 40: 'Cropland', 50: 'Built-up', 60: 'Bare / sparse vegetation', 70: 'Snow and ice', 80: 'Permanent water bodies', 90: 'Herbaceous wetland', 95: 'Mangroves', 100: 'Moss and lichen'}
res = {}
with rasterio.open(wc_p) as src:
    for pp in polys:
        fc = json.load(open(pp, encoding='utf-8'))
        for f in fc['features']:
            nm = f['properties'].get('cenario')
            a, _ = mask(src, [f['geometry']], crop=True, nodata=0, all_touched=False)
            v = a[0][a[0] > 0]
            n = v.size; u, c = np.unique(v, return_counts=True)
            res[nm] = dict(area_km2=f['properties']['area_km2'], n_pixels=int(n), fracoes_pct={LEG[int(k)]: round(100 * int(cc) / n, 1) for k, cc in zip(u, c)})
            print(nm, res[nm])
json.dump(dict(produto='ESA WorldCover 10 m 2021 v200 (tile S09W036), lido por /vsicurl/ do bucket esa-worldcover (AWS)', legenda=LEG, resultados=res), open(out_p, 'w', encoding='utf-8'), indent=1)
