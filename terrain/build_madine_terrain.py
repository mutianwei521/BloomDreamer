#!/usr/bin/env python3
"""Build a Gazebo heightmap world of Lac de Madine (Lorraine, France) from AWS Terrain Tiles.

Input : /root/madine/tiles/{x}_{y}.png  (terrarium RGB encoding, zoom 13)
        /root/usv_ws/src/vrx/...         (vrx source tree, for templates)

Output: /root/madine/madine_heightmap.png   8-bit grayscale heightmap, water surface = 0 m
        /root/madine/madine_preview.png     color preview for visual check
        /root/madine/madine_meta.json       geometry, water level, spawn point
        vrx_gz/models/madine_terrain/       terrain model (heightmap + textures)
        vrx_gz/models/madine_waves/         scaled water surface model (from coast_waves)
        vrx_gz/worlds/madine.sdf            the world file
"""
import json
import math
import os
import re
import shutil

import numpy as np
from PIL import Image, ImageDraw

TILE_Z, X0, X1, Y0, Y1 = 13, 4222, 4229, 2808, 2823  # inclusive ranges
TILE_DIR = "/root/madine/tiles"
OUT_DIR = "/root/madine"
VRX_DIR = "/root/usv_ws/src/vrx"
VRX_GZ = os.path.join(VRX_DIR, "vrx_gz")
LAKEBED_M = -8.0     # carved depth below water surface (real bathymetry not in DEM)
PAD_M = 800.0        # margin around detected water mask


def tile2lon(x, z):
    return x / 2 ** z * 360.0 - 180.0


def tile2lat(y, z):
    n = math.pi - 2 * math.pi * y / 2 ** z
    return math.degrees(math.atan(math.sinh(n)))


def noise_texture(path, base_rgb, spread, size=512):
    rng = np.random.default_rng(42)
    t = rng.integers(-spread, spread + 1, (size, size, 1)).astype(np.int16)
    t = np.clip(t + base_rgb, 0, 255).astype(np.uint8)
    t = np.dstack([t, t, t])  # grayscale replicated to RGB
    Image.fromarray(np.repeat(t, 3, axis=2)[:, :, :3]).save(path)


def dae_extent(path):
    """Return (dx, dy) physical extent of the first mesh in a COLLADA file."""
    txt = open(path, errors="ignore").read()
    m = re.search(r'<float_array[^>]*id="[^"]*POSITION[^"]*"[^>]*>(.*?)</float_array>', txt, re.S)
    vals = np.fromstring(m.group(1).strip(), sep=" ")
    pts = vals.reshape(-1, 3)
    return float(pts[:, 0].max() - pts[:, 0].min()), float(pts[:, 1].max() - pts[:, 1].min())


def main():
    ntiles_x, ntiles_y = X1 - X0 + 1, Y1 - Y0 + 1
    W, H = ntiles_x * 256, ntiles_y * 256
    img = Image.new("RGB", (W, H))
    for tx in range(X0, X1 + 1):
        for ty in range(Y0, Y1 + 1):
            tile = Image.open(os.path.join(TILE_DIR, f"{tx}_{ty}.png")).convert("RGB")
            img.paste(tile, ((tx - X0) * 256, (ty - Y0) * 256))

    a = np.asarray(img).astype(np.float32)
    hgt = a[..., 0] * 256.0 + a[..., 1] + a[..., 2] / 256.0 - 32768.0  # terrarium decode

    # Web-mercator geographic bounds of the stitched image
    lon0, lon1 = tile2lon(X0, TILE_Z), tile2lon(X1 + 1, TILE_Z)
    lat_top, lat_bot = tile2lat(Y0, TILE_Z), tile2lat(Y1 + 1, TILE_Z)
    lat_c = 0.5 * (lat_top + lat_bot)
    mppx = 40075016.686 * math.cos(math.radians(lat_c)) / (2 ** TILE_Z * 256)

    # Lake outline: the official OSM polygon (relation 1181986) — far more
    # accurate than DEM flatness heuristics. Rasterize it into the tile grid.
    poly = json.load(open("/root/madine/madine_poly.json"))["geometry"]
    rings = poly["coordinates"] if poly["type"] == "Polygon" else [poly["coordinates"][0][0]]

    def merc_n(lat):
        return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))

    n_top, n_bot = merc_n(lat_top), merc_n(lat_bot)

    def lonlat_to_px(lon, lat):
        x = (lon - lon0) / (lon1 - lon0) * W
        y = (n_top - merc_n(lat)) / (n_top - n_bot) * H
        return x, y

    mimg = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(mimg)
    for k, ring in enumerate(rings):
        pts = [tuple(lonlat_to_px(p[0], p[1])) for p in ring]
        dr.polygon(pts, fill=255 if k == 0 else 0)  # ring 0 = outer, rest = holes/islands
    mask = np.asarray(mimg) > 127

    # DEM over water is noisy around the true surface; the median inside the
    # official outline is the best estimate of the lake level.
    water_level = float(np.median(hgt[mask]))
    water_frac = float(mask.sum()) / hgt.size
    print(f"water level (median in OSM polygon): {water_level:.2f} m, "
          f"mask fraction {water_frac:.4f}, "
          f"lake area ~{mask.sum() * mppx * mppx / 1e6:.2f} km^2")
    if not (0.0005 < water_frac < 0.2):
        raise SystemExit(f"water mask implausible: fraction {water_frac:.4f}")
    ys, xs = np.nonzero(mask)
    print(f"water mask bbox px: x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()}")

    # Center the crop on the water centroid so that the world origin (0,0)
    # lands in the middle of the lake — the default WAM-V spawn point.
    # Ogre2Heightmap requires width*sampling == 2^n, so force a 512x512 crop.
    cy_w, cx_w = ys.mean(), xs.mean()
    crop = 512
    cx0 = int(round(min(max(cx_w - crop / 2, 0), W - crop)))
    cy0 = int(round(min(max(cy_w - crop / 2, 0), H - crop)))
    x_min, x_max = cx0, cx0 + crop - 1
    y_min, y_max = cy0, cy0 + crop - 1

    sub = hgt[y_min:y_max + 1, x_min:x_max + 1]
    sub_mask = mask[y_min:y_max + 1, x_min:x_max + 1]
    w_px, h_px = sub.shape[1], sub.shape[0]

    # Shift so the lake surface sits exactly at z = 0 (vrx physics assumes this).
    # Carve the lakebed inside the official OSM outline; clamp all land to at
    # least +0.5 m so plains lower than the lake level never render as flooded.
    land_h = np.maximum(sub - water_level, 0.5)
    out = np.where(sub_mask, LAKEBED_M, land_h)

    lo = min(LAKEBED_M - 0.5, float(np.floor(np.percentile(out, 0.2))))
    hi = max(float(np.ceil(np.percentile(out, 99.9))), 5.0)
    q = np.clip(out, lo, hi)
    gray = np.round((q - lo) / (hi - lo) * 255.0).astype(np.uint8)
    Image.fromarray(gray, "L").save(os.path.join(OUT_DIR, "madine_heightmap.png"))

    # Color preview: blue water, land green->brown by elevation
    water = q <= 0.5
    t = np.clip((q - 0.5) / max(hi - 0.5, 1.0), 0, 1)
    r = np.where(water, 40, 120 + 100 * t)
    g = np.where(water, 90, 150 - 40 * t)
    b = np.where(water, 160, 90 - 60 * t)
    rgb = np.dstack([r, g, b]).clip(0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(os.path.join(OUT_DIR, "madine_preview.png"))

    size_x, size_y = w_px * mppx, h_px * mppx
    # world origin = lake centroid (crop was centered on it) — exact inverse mercator
    center_lon = lon0 + cx_w / W * (lon1 - lon0)
    n_c = n_top - cy_w / H * (n_top - n_bot)
    center_lat = math.degrees(2 * math.atan(math.exp(n_c)) - math.pi / 2)

    meta = {
        "heightmap_px": [w_px, h_px],
        "world_size_m": [size_x, size_y, hi - lo],
        "min_height_m": lo,
        "max_height_m": hi,
        "water_level_dem_m": water_level,
        "lakebed_depth_m": LAKEBED_M,
        "meters_per_pixel": mppx,
        "center_lonlat": [center_lon, center_lat],
        "lake_area_px": int(sub_mask.sum()),
    }
    with open(os.path.join(OUT_DIR, "madine_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))

    # ---------------- terrain model ----------------
    tdir = os.path.join(VRX_GZ, "models", "madine_terrain")
    os.makedirs(os.path.join(tdir, "textures"), exist_ok=True)
    shutil.copy(os.path.join(OUT_DIR, "madine_heightmap.png"),
                os.path.join(tdir, "madine_heightmap.png"))
    noise_texture(os.path.join(tdir, "textures", "grass.png"), 105, 12)
    noise_texture(os.path.join(tdir, "textures", "dirt.png"), 128, 14)

    with open(os.path.join(tdir, "model.config"), "w") as f:
        f.write("""<?xml version="1.0"?>
<model>
  <name>madine_terrain</name>
  <version>1.0</version>
  <sdf version="1.11">model.sdf</sdf>
  <author><name>generated from AWS Terrain Tiles (Copernicus/SRTM DEM)</name></author>
  <description>Terrain around Lac de Madine, Lorraine, France. Water surface at z=0.</description>
</model>
""")

    hm_common = f"""            <uri>madine_heightmap.png</uri>
            <size>{size_x:.1f} {size_y:.1f} {hi - lo:.1f}</size>
            <pos>0 0 {lo:.1f}</pos>"""
    with open(os.path.join(tdir, "model.sdf"), "w") as f:
        f.write(f"""<?xml version="1.0"?>
<sdf version="1.11">
  <model name="madine_terrain">
    <static>true</static>
    <link name="link">
      <collision name="collision">
        <pose>0 0 {lo:.1f} 0 0 0</pose>
        <geometry>
          <heightmap>
            <uri>madine_heightmap.png</uri>
            <size>{size_x:.1f} {size_y:.1f} {hi - lo:.1f}</size>
          </heightmap>
        </geometry>
      </collision>
      <visual name="visual">
        <cast_shadows>true</cast_shadows>
        <geometry>
          <heightmap>
{hm_common}
            <texture>
              <size>50</size>
              <diffuse>textures/grass.png</diffuse>
              <normal>textures/grass.png</normal>
            </texture>
            <texture>
              <size>50</size>
              <diffuse>textures/dirt.png</diffuse>
              <normal>textures/dirt.png</normal>
            </texture>
            <blend>
              <min_height>{max(hi * 0.35, 5.0):.1f}</min_height>
              <fade_dist>{max(hi * 0.25, 5.0):.1f}</fade_dist>
            </blend>
          </heightmap>
        </geometry>
      </visual>
    </link>
  </model>
</sdf>
""")

    # ---------------- scaled water surface model ----------------
    cw = os.path.join(VRX_GZ, "models", "coast_waves")
    mw = os.path.join(VRX_GZ, "models", "madine_waves")
    if os.path.isdir(mw):
        shutil.rmtree(mw)
    shutil.copytree(cw, mw)
    dx, dy = dae_extent(os.path.join(mw, "meshes", "waterlow.dae"))
    wave_scale = max(math.ceil(max(size_x, size_y) / max(dx, dy)), 1)
    print(f"coast_waves mesh extent: {dx:.0f} x {dy:.0f} m -> scale x{wave_scale}")
    sdf_path = os.path.join(mw, "model.sdf")
    sdf = open(sdf_path).read()
    sdf = sdf.replace("<uri>meshes/waterlow.dae</uri>",
                      f"<uri>meshes/waterlow.dae</uri>\n            <scale>{wave_scale} {wave_scale} 1</scale>")
    sdf = sdf.replace("<rescale>0.125</rescale>",
                      f"<rescale>{0.125 / wave_scale:.4f}</rescale>")
    sdf = sdf.replace('name="waves"', 'name="madine_waves"')
    open(sdf_path, "w").write(sdf)

    # ---------------- world file, derived from nbpark.sdf ----------------
    src = open(os.path.join(VRX_GZ, "worlds", "nbpark.sdf")).read()
    src = src.replace("<world name=\"nbpark\">", "<world name=\"madine\">")
    src = src.replace("<latitude_deg>27.367256</latitude_deg>",
                      f"<latitude_deg>{center_lat:.6f}</latitude_deg>")
    src = src.replace("<longitude_deg>-82.451120</longitude_deg>",
                      f"<longitude_deg>{center_lon:.6f}</longitude_deg>")
    src = re.sub(
        r"<include>\s*<pose>0 0 -1 0 0 0</pose>\s*"
        r"<uri>https://fuel\.gazebosim\.org/1\.0/openrobotics/models/nathan_benderson_park</uri>\s*</include>",
        "<include>\n      <pose>0 0 0 0 0 0</pose>\n      <uri>madine_terrain</uri>\n    </include>",
        src)
    src = src.replace("<uri>coast_waves</uri>", "<uri>madine_waves</uri>")
    # third-person view: initial GUI camera right behind/above the WAM-V.
    # SDF/GUI camera forward is +X of its own frame -> yaw 0 looks toward +X
    # (the boat at the world origin), pitch 0.46 looks down ~26 degrees.
    src = src.replace(
        "<camera_pose>-181.9 1147.8 28.1 0 0.25 -1.18</camera_pose>",
        "<camera_pose>-12 0 6 0 0.46 0</camera_pose>")
    # Note: <gui><camera><track_visual> is NOT parsed by gz-sim 8 (logs
    # "<gui><camera> can't be converted yet"); use right-click -> Follow
    # in the GUI for a chase camera. And the world-level PosePublisher
    # errors out (model-only) while SceneBroadcaster already publishes
    # /world/madine/pose/info, so neither block is injected.
    # calmer lake water than the coastal default
    src = src.replace("double_value: 0.3", "double_value: 0.12")   # wave gain
    src = src.replace("double_value: 5\n", "double_value: 3.5\n")  # wave period
    open(os.path.join(VRX_GZ, "worlds", "madine.sdf"), "w").write(src)
    print("world written:", os.path.join(VRX_GZ, "worlds", "madine.sdf"))

    # training variant: release the real-time-factor cap so the headless
    # server runs as fast as the CPU/GPU allow (RL data collection)
    train_src = src.replace(
        "<world name=\"madine\">", "<world name=\"madine_train\">").replace(
        "<real_time_factor>1.0</real_time_factor>",
        "<real_time_factor>100.0</real_time_factor>")
    open(os.path.join(VRX_GZ, "worlds", "madine_train.sdf"), "w").write(train_src)
    print("world written:", os.path.join(VRX_GZ, "worlds", "madine_train.sdf"))


if __name__ == "__main__":
    main()
