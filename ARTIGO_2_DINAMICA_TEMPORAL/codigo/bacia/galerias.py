"""Indicador da influencia das galerias (rede de drenagem da Prefeitura do Recife, dados abertos) sobre o divisor da bacia.
Componentes conexas da rede (linhas com tampao de 1 m) que tocam o Cavouco/Caiara (<=12 m da linha OSM) e nao tocam outros cursos d'agua."""
import sys, json, re, numpy as np, shapely
from shapely.geometry import shape, LineString, box
from shapely.ops import unary_union
from pyproj import Transformer
from collections import Counter
rede_p, osm_p, bac_p, rh_p, out_p = sys.argv[1:6]
tr = Transformer.from_crs(4326, 31985, always_xy=True); inv = Transformer.from_crs(31985, 4326, always_xy=True)
P = lambda g: shapely.transform(g, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
B = box(-34.985, -8.075, -34.905, -8.020)
rede = json.load(open(rede_p, encoding='utf-8'))
tipos = Counter(f['properties'].get('REDE_TIPO') for f in rede['features'])
lines = []
for f in rede['features']:
    g = shape(f['geometry'])
    if g.is_empty or not g.intersects(B): continue
    lines.append((P(g), f['properties'].get('REDE_TIPO')))
print('tipos (todo Recife):', tipos.most_common()); print('linhas na janela:', len(lines))
osm = json.load(open(osm_p, encoding='utf-8'))
pat = re.compile(r'cavou?co', re.I)
W_ = [e for e in osm['elements'] if e['type'] == 'way' and 'geometry' in e]
Lw = lambda e: P(LineString([(p['lon'], p['lat']) for p in e['geometry']]))
cav_ids = {e['id'] for e in W_ if pat.search(e.get('tags', {}).get('name') or '')} | {199663968, 772281207, 824282594, 824282595, 824282596}
cav = unary_union([Lw(e) for e in W_ if e['id'] in cav_ids])
oth = unary_union([Lw(e) for e in W_ if e['id'] not in cav_ids])
rh = json.load(open(rh_p, encoding='utf-8'))
agua = unary_union([P(shape(f['geometry'])) for f in rh['features'] if shape(f['geometry']).intersects(B)])
bac = json.load(open(bac_p, encoding='utf-8'))
poly = [P(shape(f['geometry'])) for f in bac['features'] if f['properties']['cenario'] == 'rede_osm_toda'][0]
comps = unary_union([l.buffer(1.0) for l, _ in lines])
comps = list(getattr(comps, 'geoms', [comps]))
cav_buf = cav.buffer(12); oth_buf = oth.buffer(12)
# corpos d'agua do Recife que nao sao o Cavouco/Caiara
agua_oth = agua.difference(cav.buffer(20))
res = Counter(); geoms_only_cav = []
for c in comps:
    tc = c.intersects(cav_buf); to = c.intersects(oth_buf) or c.intersects(agua_oth)
    k = 'so_cavouco' if tc and not to else ('cavouco_e_outros' if tc and to else ('so_outros' if to else 'sem_descarga_identificada'))
    # comprimento aproximado = area do tampao / 2 m
    ln = c.area / 2.0
    res[k + '_km'] += ln / 1000
    res[k + '_dentro_bacia_km'] += c.intersection(poly).area / 2000
    if k == 'so_cavouco': geoms_only_cav.append(c)
out = {k: round(v, 2) for k, v in res.items()}
oc = unary_union(geoms_only_cav) if geoms_only_cav else None
if oc is not None:
    hull_out = oc.buffer(60).difference(poly)
    out['so_cavouco_tampao60m_fora_da_bacia_km2'] = round(hull_out.area / 1e6, 3)
    out['bacia_mais_tampao60m_das_galerias_so_cavouco_km2'] = round(poly.union(oc.buffer(60)).area / 1e6, 3)
print(json.dumps(out, indent=1))
json.dump(dict(tipos=tipos.most_common(), resumo=out), open(out_p, 'w', encoding='utf-8'), indent=1)
# sensibilidade: bacia ajustada = (bacia MDE U tampao das galerias so-Cavouco) - (tampao das galerias so-outros que nao toca galerias so-Cavouco)
so_out = [c for c in comps if (c.intersects(oth_buf) or c.intersects(agua_oth)) and not c.intersects(cav_buf)]
oo = unary_union(so_out)
sens = {}
for bf in (30, 60, 90):
    add = oc.buffer(bf); rem = oo.buffer(bf).difference(add)
    adj = poly.union(add).difference(rem)
    adj = max(getattr(adj, 'geoms', [adj]), key=lambda g: g.area) if adj.geom_type == 'MultiPolygon' else adj
    sens[f'tampao_{bf}m'] = dict(area_km2=round(adj.area / 1e6, 3), acrescimo_km2=round(poly.union(add).area / 1e6 - poly.area / 1e6, 3), remocao_km2=round(poly.intersection(rem).area / 1e6, 3))
    if bf == 60:
        geo = shapely.transform(adj, lambda xy: np.column_stack(inv.transform(xy[:, 0], xy[:, 1])))
        json.dump(dict(type='FeatureCollection', features=[dict(type='Feature', properties=dict(cenario='mde_ajustado_galerias_60m', area_km2=round(adj.area / 1e6, 3),
            metodo='bacia GLO-30 (rede OSM toda) + tampao de 60 m das galerias conectadas so ao Cavouco/Caiara - tampao de 60 m das galerias conectadas so a outros cursos; indicador grosseiro'), geometry=shapely.geometry.mapping(geo))]),
            open(out_p.replace('.json', '_bacia_ajustada60m.geojson'), 'w', encoding='utf-8'))
print(json.dumps(sens, indent=1))
d = json.load(open(out_p, encoding='utf-8')); d['sensibilidade'] = sens; json.dump(d, open(out_p, 'w', encoding='utf-8'), indent=1)
