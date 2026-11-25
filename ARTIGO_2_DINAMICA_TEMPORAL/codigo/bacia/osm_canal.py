"""Analisa o extrato Overpass: trechos do Canal/Riacho do Cavouco, comprimento, foz no Capibaribe."""
import json, sys, re
from pyproj import Geod, Transformer
from shapely.geometry import LineString, Point, mapping
from shapely.ops import linemerge, unary_union, transform
osm = json.load(open(sys.argv[1], encoding='utf-8'))
out = sys.argv[2]
g = Geod(ellps='WGS84')
pat = re.compile(r'cavou?co', re.I)
ways = [e for e in osm['elements'] if e['type'] == 'way' and 'geometry' in e]
def ls(e): return LineString([(p['lon'], p['lat']) for p in e['geometry']])
def glen(l): return g.geometry_length(l)
cav = [e for e in ways if pat.search(e.get('tags', {}).get('name', '') or '')]
cap = [e for e in ways if 'Capibaribe' in (e.get('tags', {}).get('name', '') or '')]
print('Cavouco ways:', len(cav))
rows = []
for e in cav:
    t = e['tags']; l = ls(e)
    rows.append(dict(id=e['id'], name=t.get('name'), waterway=t.get('waterway'), tunnel=t.get('tunnel'), covered=t.get('covered'), layer=t.get('layer'), length_m=round(glen(l), 1), start=l.coords[0], end=l.coords[-1]))
    print(rows[-1])
merged = linemerge(unary_union([ls(e) for e in cav]))
print('merged type', merged.geom_type, 'n parts', len(getattr(merged, 'geoms', [merged])))
tot = sum(r['length_m'] for r in rows)
print('total length (sum of ways, m):', round(tot, 1))
capu = unary_union([ls(e) for e in cap])
# foz: extremo da rede do Cavouco mais proximo do Capibaribe
tr = Transformer.from_crs(4326, 31985, always_xy=True)
capu_m = transform(tr.transform, capu)
parts = list(getattr(merged, 'geoms', [merged]))
ends = []
for p in parts:
    for c in (p.coords[0], p.coords[-1]):
        d = capu_m.distance(transform(tr.transform, Point(c)))
        ends.append((d, c))
ends.sort()
print('ends nearest to Capibaribe (m, lon/lat):', ends[:4])
print('ends farthest:', ends[-3:])
# tributarios sem nome que tocam o Cavouco
mm = transform(tr.transform, merged)
trib = []
for e in ways:
    if e in cav: continue
    t = e.get('tags', {})
    if 'Capibaribe' in (t.get('name') or ''): continue
    l = transform(tr.transform, ls(e))
    if l.distance(mm) < 5:
        trib.append(dict(id=e['id'], name=t.get('name'), waterway=t.get('waterway'), tunnel=t.get('tunnel'), length_m=round(glen(ls(e)), 1)))
print('ways touching Cavouco (<5 m):'); [print(' ', x) for x in trib]
json.dump(dict(ways=rows, total_m=tot, foz_lonlat=ends[0][1], foz_dist_capibaribe_m=ends[0][0], touching=trib,
               osm_base=osm['osm3s']['timestamp_osm_base']), open(out, 'w', encoding='utf-8'), indent=1, default=str)
json.dump(dict(type='FeatureCollection', features=[dict(type='Feature', properties=dict(id=e['id'], name=e['tags'].get('name'), waterway=e['tags'].get('waterway')), geometry=mapping(ls(e))) for e in cav]),
          open(out.replace('.json', '_linhas.geojson'), 'w', encoding='utf-8'))
