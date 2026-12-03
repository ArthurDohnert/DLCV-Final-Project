"""Cenas de Marte (cratera Jezero) para o visualizador, a partir dos produtos HiRISE da USGS.

O terreno vem do modelo digital de terreno (DTM, 1 m/px) que a USGS gerou por estéreo
fotogramétrico de pares HiRISE para o pouso do Perseverance; a textura vem do ortomosaico
HiRISE (25 cm/px, banda vermelha, tons de cinza). Lê só a janela necessária direto do servidor
(HTTP range via GDAL), sem baixar os arquivos inteiros (1,8 GB e 3,2 GB).

Duas cenas:
  pouso  - quadrado centrado no local de pouso do Perseverance (Octavia E. Butler Landing)
  delta  - quadrado de maior relevo dentro de uma região a oeste do pouso (frente do delta),
           escolhido automaticamente pelo desvio-padrão da elevação numa leitura de baixa resolução

As cenas são acrescentadas ao viewer/data.js já existente (as 4 cenas da Terra continuam lá).
Requer rasterio (pip install rasterio==1.4.3; as rodas já trazem o GDAL).

Uso (PCAD, nó de login, que tem internet):
  python -m src.mars_export --append viewer/data.js
"""
import argparse
import base64
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from src.viewer_export import MAX_SLOPE, MESH, ROVER, b64_heights, block_mean, check_on_truth, plan

BASE = "https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/mars2020_trn/HiRISE/"
DTM_URL = BASE + "JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif"
ORTHO_URL = BASE + "JEZ_hirise_soc_006_orthoMosaic_25cm_Eqc_latTs0_lon0_first.tif"
MARS_LONLAT = "+proj=longlat +a=3396190 +b=3396190 +no_defs"
LANDING = (18.4447, 77.4508)             # Octavia E. Butler Landing (lat N, lon E)
DELTA_REGION = (18.40, 18.50, 77.36, 77.45)   # lat_min, lat_max, lon_min, lon_max: oeste do pouso
PX = 1024                                 # resolução da textura e da altura antes da malha


def to_xy(src, lat, lon):
    from rasterio.crs import CRS
    from rasterio.warp import transform
    xs, ys = transform(CRS.from_proj4(MARS_LONLAT), src.crs, [lon], [lat])
    return xs[0], ys[0]


def read_box(src, cx, cy, size_m, out_px, band=1):
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    h = size_m / 2
    win = from_bounds(cx - h, cy - h, cx + h, cy + h, src.transform)
    a = src.read(band, window=win, out_shape=(out_px, out_px), resampling=Resampling.bilinear,
                 boundless=True, masked=True)
    return np.ma.filled(a.astype(np.float64), np.nan)


def most_relief(dtm, size_m, step_m=20.0):
    """Centro (x, y) do quadrado size_m com maior desvio-padrão de elevação na região do delta."""
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    la0, la1, lo0, lo1 = DELTA_REGION
    x0, y0 = to_xy(dtm, la0, lo0)
    x1, y1 = to_xy(dtm, la1, lo1)
    xmin, xmax, ymin, ymax = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
    w, h = int((xmax - xmin) / step_m), int((ymax - ymin) / step_m)
    a = dtm.read(1, window=from_bounds(xmin, ymin, xmax, ymax, dtm.transform), out_shape=(h, w),
                 resampling=Resampling.average, boundless=True, masked=True)
    a = np.ma.filled(a.astype(np.float64), np.nan)
    k = int(size_m / step_m)
    best, arg = -1.0, None
    for i in range(0, h - k, max(1, k // 6)):
        for j in range(0, w - k, max(1, k // 6)):
            blk = a[i:i + k, j:j + k]
            if np.isnan(blk).mean() > 0.02:
                continue
            s = float(np.nanstd(blk))
            if s > best:
                best, arg = s, (i, j)
    if arg is None:
        raise SystemExit("Nenhum quadrado sem lacunas na região do delta; ajuste DELTA_REGION.")
    i, j = arg
    cx = xmin + (j + k / 2) * step_m
    cy = ymax - (i + k / 2) * step_m
    print(f"  delta: quadrado de maior relevo com desvio-padrão {best:.1f} m")
    return cx, cy


def scene(dtm, ortho, cx, cy, size_m, pair, label):
    z = read_box(dtm, cx, cy, size_m, PX)
    gap = float(np.isnan(z).mean())
    if gap > 0.05:
        raise SystemExit(f"{label}: {gap:.0%} da janela sem dados no DTM; escolha outro centro.")
    z = np.where(np.isnan(z), np.nanmedian(z), z)
    h = (z - np.percentile(z, 0.5)).astype(np.float32)          # altura relativa ao ponto mais baixo
    g = read_box(ortho, *to_xy(ortho, *xy_to_latlon(dtm, cx, cy)), size_m, PX)
    lo, hi = np.nanpercentile(g, [1, 99])
    g8 = np.clip((np.nan_to_num(g, nan=lo) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    buf = io.BytesIO(); Image.fromarray(np.stack([g8] * 3, -1)).save(buf, "JPEG", quality=85)

    cell = size_m / ROVER
    coarse = block_mean(h, ROVER)
    start, goal = (6, 6), (ROVER - 7, ROVER - 7)
    path = plan(coarse, cell, start, goal)
    length = sum(cell * math.hypot(a - i, b - j) for (i, j), (a, b) in zip(path, path[1:]))
    relief = float(np.percentile(h, 99.5))
    print(f"{label}: {size_m:.0f} m, relevo {relief:.0f} m, rota automática {len(path)} pontos, {length:.0f} m")
    return {
        "pair": pair, "label": label, "size_m": float(size_m), "mesh": MESH, "rover_grid": ROVER,
        "max_slope": MAX_SLOPE, "metrics": {}, "vmax": float(max(20.0, 10 * math.ceil(relief / 10))),
        "eyebrow": "HiRISE · Marte · cratera Jezero",
        "note": "Terreno: DTM HiRISE da USGS (estéreo fotogramétrico, 1 m/px). Imagem: ortomosaico HiRISE, banda vermelha.",
        "heights": {"real": b64_heights(block_mean(h, MESH))},
        "texture": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
        "routes": {"real": {"path": path, "length_m": round(length, 1),
                            "blocked_steps_on_truth": check_on_truth(path, coarse, cell) if path else None}},
    }


def xy_to_latlon(src, x, y):
    from rasterio.crs import CRS
    from rasterio.warp import transform
    lons, lats = transform(src.crs, CRS.from_proj4(MARS_LONLAT), [x], [y])
    return lats[0], lons[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--append", default="viewer/data.js", help="data.js existente; as cenas de Marte são acrescentadas")
    ap.add_argument("--size-pouso", type=float, default=1200.0, help="lado do quadrado do pouso (m)")
    ap.add_argument("--size-delta", type=float, default=1500.0, help="lado do quadrado do delta (m)")
    ap.add_argument("--dtm", default=DTM_URL)
    ap.add_argument("--ortho", default=ORTHO_URL)
    args = ap.parse_args()

    import rasterio
    env = rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                       GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="TRUE")
    url = lambda u: "/vsicurl/" + u if u.startswith("http") else u     # caminho local também serve (testes)
    with env, rasterio.open(url(args.dtm)) as dtm, rasterio.open(url(args.ortho)) as ortho:
        print(f"DTM: {dtm.width}x{dtm.height} px, {dtm.res[0]:.2f} m/px | orto: {ortho.width}x{ortho.height} px, "
              f"{ortho.res[0]:.2f} m/px | overviews no orto: {ortho.overviews(1)[:4]}")
        tiles = [scene(dtm, ortho, *to_xy(dtm, *LANDING), args.size_pouso, "JEZERO_POUSO_", "Marte: local de pouso"),
                 scene(dtm, ortho, *most_relief(dtm, args.size_delta), args.size_delta, "JEZERO_DELTA_",
                       "Marte: frente do delta")]

    out = Path(args.append)
    pre = "window.VIEWER_DATA = "
    data = {"tiles": []}
    if out.exists():
        s = out.read_text(encoding="utf-8").strip()
        data = json.loads(s[len(pre):].rstrip(";"))
        data.setdefault("tiles", [data] if "pair" in data else [])
    data["tiles"] = [t for t in data["tiles"] if not t["pair"].startswith("JEZERO")] + tiles
    out.write_text(pre + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"{out} gravado ({out.stat().st_size / 1e6:.2f} MB, {len(data['tiles'])} cenas)")


if __name__ == "__main__":
    main()
