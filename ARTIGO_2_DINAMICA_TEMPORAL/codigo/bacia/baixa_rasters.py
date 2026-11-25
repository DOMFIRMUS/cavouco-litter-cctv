"""Le por requisicoes de intervalo (/vsicurl/) janelas do Copernicus GLO-30 e do ESA WorldCover 2021 v200 e grava recortes locais."""
import sys, rasterio
from rasterio.windows import from_bounds
W, S, E, N = -35.0, -8.10, -34.88, -8.00
jobs = {
 'cop30_recorte.tif': '/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_S09_00_W035_00_DEM/Copernicus_DSM_COG_10_S09_00_W035_00_DEM.tif',
 'worldcover2021_recorte.tif': '/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_S09W036_Map.tif',
}
outdir = sys.argv[1]
for name, url in jobs.items():
    with rasterio.open(url) as src:
        print(name, src.bounds, src.res, src.crs)
        win = from_bounds(W, S, E, N, src.transform).round_offsets().round_lengths()
        a = src.read(1, window=win)
        prof = src.profile.copy(); prof.update(height=a.shape[0], width=a.shape[1], transform=src.window_transform(win), compress='deflate', tiled=False)
        prof.pop('blockxsize', None); prof.pop('blockysize', None)
        with rasterio.open(f'{outdir}/{name}', 'w', **prof) as dst: dst.write(a, 1)
        print(' ->', a.shape, a.min(), a.max())
