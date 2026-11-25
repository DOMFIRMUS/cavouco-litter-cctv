# Catchment of the Canal do Cavouco: delineation and land cover (Article 2, Supplementary material S6)

Run once on 24–25 November 2026 with public data; the scripts are in `ARTIGO_2_DINAMICA_TEMPORAL/codigo/bacia/` and take
all paths as arguments. They need `rasterio`, `pysheds`, `shapely` and `pyproj`.

1. `osm_canal.py <osm.json> <out.json>`: OpenStreetMap waterways from the Overpass API with the query in
   `consulta_overpass.txt` (window 8.09–8.00° S, 35.00–34.88° W; the OSM time stamp is stored in `osm_cavouco.json`);
   gives the canal line, its length and the outlet at the Capibaribe (`osm_cavouco.json`, `osm_cavouco_linhas.geojson`).
2. `baixa_rasters.py <out_dir>`: windowed reads, over HTTP, of the Copernicus DEM GLO-30 tile S09 W035 (AWS Open Data
   bucket `copernicus-dem-30m`) and of the ESA WorldCover 2021 v200 tile S09W036 (bucket `esa-worldcover`).
3. `delineia.py <dem.tif> <osm.json> <recursos_hidricos.geojson> <out_dir>`: reprojects the DEM to SIRGAS 2000 / UTM 25S
   at 30 m, burns the mapped channels (only the Cavouco and its connected tributaries, or the whole OSM network; burn
   depths of 5, 10 and 20 m), fills, routes (D8, pysheds) and delineates the catchment at the outlet; the Capibaribe
   polygon comes from the "Recursos Hídricos" layer of the open-data portal of Recife (dados.recife.pe.gov.br). Results:
   `bacia_cavouco_glo30_cenarios.geojson`, `delineacao_cenarios.json` (2.78–3.29 km²).
4. `galerias.py <rede_drenagem.geojson> <osm.json> <bacia.geojson> <recursos_hidricos.geojson> <out.json>`: a rough
   indicator of how the storm-drain network of Recife (open-data layer "Rede de Drenagem") moves the divides: drain
   components connected to the Cavouco or the Caiara, buffered by 30, 60 and 90 m (`galerias_indicador.json`,
   `galerias_indicador_bacia_ajustada60m.geojson`; 3.9–4.6 km²).
5. `uso_solo.py <worldcover.tif> <bacia.geojson> <out.json>`: land-cover fractions in each catchment polygon
   (`uso_solo_worldcover.json`; independent recount with three pixel rules in `uso_solo_recontagem.json`).
6. `arvores_campus.py`: share of the tree-cover pixels of the catchment that lie on the UFPE campus (OSM polygon of the
   campus; `arvores_campus.json`).

`mapa_bacia_cavouco.png` shows the canal, the delineated catchments and the outlet. Published values compared in S6:
3.43 km² (Fonseca Neto, 2016, SRTM), 3.70 km² (Recife sanitation plan, 2018, Table 19: 281.05 ha Cavouco + 88.63 ha
Caiara) and 4.26 km² (sum of the 11 sub-catchments of Fonseca Neto, 2018, Table 3).
