"""Delimita a bacia do Canal do Cavouco no Copernicus GLO-30 com queima da rede do OSM.
Uso: python -I delineia.py <dem_recorte.tif> <osm.json> <rh_recife.geojson> <saida_dir>
Cenarios: queima so do Cavouco (+afluentes que tocam nele) vs. queima de toda a rede OSM; profundidades 5, 10 e 20 m."""
import sys, json, re, numpy as np, rasterio
from rasterio.warp import reproject, Resampling, calculate_default_transform
from rasterio.features import rasterize, shapes
from pyproj import Transformer
from shapely.geometry import LineString, Point, shape, mapping
from shapely.ops import unary_union, substring
import shapely
if not hasattr(np, "in1d"): np.in1d = lambda a, b, **k: np.isin(np.ravel(a), b, **k)  # numpy>=2.4 removeu in1d
from pysheds.grid import Grid

dem_in, osm_in, rh_in, outd = sys.argv[1:5]
EPSG = 31985  # SIRGAS 2000 / UTM 25S
RES = 30.0
tr = Transformer.from_crs(4326, EPSG, always_xy=True)
def proj(g): return shapely.transform(g, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))

# 1) DEM -> UTM 30 m (bilinear)
with rasterio.open(dem_in) as src:
    t, w, h = calculate_default_transform(src.crs, f'EPSG:{EPSG}', src.width, src.height, *src.bounds, resolution=RES)
    dem = np.full((h, w), np.nan, 'float32')
    reproject(src.read(1), dem, src_transform=src.transform, src_crs=src.crs, dst_transform=t, dst_crs=f'EPSG:{EPSG}', resampling=Resampling.bilinear, dst_nodata=np.nan)
prof = dict(driver='GTiff', height=h, width=w, count=1, dtype='float32', crs=f'EPSG:{EPSG}', transform=t, nodata=-9999.0)
dem[np.isnan(dem)] = -9999.0

# 2) rede OSM
osm = json.load(open(osm_in, encoding='utf-8'))
ways = [e for e in osm['elements'] if e['type'] == 'way' and 'geometry' in e]
L = lambda e: proj(LineString([(p['lon'], p['lat']) for p in e['geometry']]))
pat = re.compile(r'cavou?co', re.I)
cav = [e for e in ways if pat.search(e.get('tags', {}).get('name', '') or '')]
cav_line = shapely.line_merge(unary_union([L(e) for e in cav]))
trib = [e for e in ways if e not in cav and 'Capibaribe' not in (e.get('tags', {}).get('name') or '') and L(e).distance(cav_line) < 5]
cap = [e for e in ways if 'Capibaribe' in (e.get('tags', {}).get('name') or '')]
allw = [e for e in ways if e.get('tags', {}).get('waterway') in ('river', 'stream', 'canal', 'drain', 'ditch')]

# orientacao: fim junto ao Capibaribe
capu = unary_union([L(e) for e in cap])
if Point(cav_line.coords[0]).distance(capu) < Point(cav_line.coords[-1]).distance(capu):
    cav_line = shapely.reverse(cav_line)
# poligono do Capibaribe (Recife, Recursos Hidricos) -> ponto da margem (foz)
rh = json.load(open(rh_in, encoding='utf-8'))
cap_poly = unary_union([proj(shape(f['geometry'])) for f in rh['features'] if 'CAPIBARIBE' in (f['properties'].get('NMRECHIDRIC') or '').upper()])
inter = cav_line.intersection(cap_poly.boundary)
pts = [inter] if inter.geom_type == 'Point' else list(getattr(inter, 'geoms', []))
s_bank = min(cav_line.project(p) for p in pts) if pts else cav_line.length
bank = cav_line.interpolate(s_bank)
inv = Transformer.from_crs(EPSG, 4326, always_xy=True)
info = dict(cav_len_osm_m=cav_line.length, s_bank_m=s_bank, bank_lonlat=inv.transform(bank.x, bank.y),
            junction_lonlat=inv.transform(*cav_line.coords[-1]), n_trib=len(trib), trib_ids=[e['id'] for e in trib])
print(info)

def run(burn_set, depth, outlet_back_m, line=None, s_out=None, snap_r=2):
    lines = [L(e) for e in burn_set]
    mask = rasterize([(mapping(l), 1) for l in lines], out_shape=(h, w), transform=t, all_touched=True, dtype='uint8').astype(bool)
    d = dem.copy(); valid = d > -9000
    d[mask & valid] -= depth
    # rio Capibaribe tambem queimado (exutorio coerente)
    cm = rasterize([(mapping(l), 1) for l in [L(e) for e in cap]], out_shape=(h, w), transform=t, all_touched=True, dtype='uint8').astype(bool)
    d[cm & valid] -= depth
    tmp = f'{outd}/_dem_burn.tif'
    with rasterio.open(tmp, 'w', **prof) as dst: dst.write(d, 1)
    g = Grid.from_raster(tmp); r = g.read_raster(tmp)
    r = g.fill_pits(r); r = g.fill_depressions(r); r = g.resolve_flats(r)
    fdir = g.flowdir(r); acc = g.accumulation(fdir)
    # exutorio: ponto na linha do Cavouco a outlet_back_m a montante da margem; encaixa na celula de maior acumulacao queimada a ate 1 celula
    line = cav_line if line is None else line
    s_out = s_bank if s_out is None else s_out
    p = line.interpolate(max(s_out - outlet_back_m, 0))
    col, row = ~t * (p.x, p.y); col, row = int(col), int(row)
    best = None
    snapmask = rasterize([(mapping(line), 1)], out_shape=(h, w), transform=t, all_touched=True, dtype='uint8').astype(bool)
    for dr in range(-snap_r, snap_r + 1):
        for dc in range(-snap_r, snap_r + 1):
            rr, cc = row + dr, col + dc
            if mask[rr, cc] and snapmask[rr, cc] and not cm[rr, cc] and (best is None or acc[rr, cc] > acc[best]): best = (rr, cc)
    rr, cc = best
    x, y = t * (cc + 0.5, rr + 0.5)
    catch = g.catchment(x=cc, y=rr, fdir=fdir, xytype='index')
    cm_arr = np.asarray(catch).astype('uint8')
    polys = [shape(s) for s, v in shapes(cm_arr, mask=cm_arr == 1, transform=t)]
    poly = unary_union(polys)
    return poly, cm_arr.sum() * RES * RES, (x, y)

res = {}
sets = {'cavouco_afluentes': cav + trib, 'rede_osm_toda': allw}
polys_out = {}
for sname, sset in sets.items():
    for depth in (5, 10, 20):
        for back in (60, 150):
            poly, area, xy = run(sset, depth, back)
            k = f'{sname}|queima{depth}m|exut{back}m'
            res[k] = dict(area_km2=round(area / 1e6, 3), outlet_lonlat=inv.transform(*xy), n_parts=len(getattr(poly, 'geoms', [poly])))
            print(k, res[k])
            if depth == 10 and back == 60: polys_out[sname] = poly
json.dump(dict(info=info, cenarios=res), open(f'{outd}/delineacao_cenarios.json', 'w', encoding='utf-8'), indent=1, default=list)
feats = []
for sname, pl in polys_out.items():
    geo = shapely.transform(pl, lambda xy: np.column_stack(inv.transform(xy[:, 0], xy[:, 1])))
    feats.append(dict(type='Feature', properties=dict(cenario=sname, metodo='Copernicus GLO-30 (30 m, reprojetado p/ EPSG:31985) + queima de 10 m da rede OSM; fill/flats/D8 (pysheds); exutorio 60 m a montante da margem do Capibaribe',
        area_km2=round(pl.area / 1e6, 3), crs_area='EPSG:31985'), geometry=mapping(geo)))
json.dump(dict(type='FeatureCollection', features=feats), open(f'{outd}/bacia_cavouco_glo30_cenarios.geojson', 'w', encoding='utf-8'))

# sub-bacia do Canal do Caiara (way OSM 199663968, 944 m, sem nome no OSM; o PDDR da 930 m), exutorio 30 m antes da juncao com o Cavouco
cai = [e for e in ways if e['id'] == 199663968][0]
cl = L(cai)
if Point(cl.coords[0]).distance(cav_line) < Point(cl.coords[-1]).distance(cav_line): cl = shapely.reverse(cl)
sub = {}
for sname, sset in sets.items():
    pl, area, xy = run(sset, 10, 90, line=cl, s_out=cl.length, snap_r=1)
    sub[sname] = dict(caiara_area_km2=round(area / 1e6, 3), outlet_lonlat=inv.transform(*xy))
    print('Caiara', sname, sub[sname])
d = json.load(open(f'{outd}/delineacao_cenarios.json', encoding='utf-8')); d['sub_caiara'] = sub
json.dump(d, open(f'{outd}/delineacao_cenarios.json', 'w', encoding='utf-8'), indent=1, default=list)
