# -*- coding: utf-8 -*-
"""field_node.py — the bloom concentration field as a ROS 2 node.

Step 1.2 of the bloom-front-tracking plan: a dynamic 2D cyanobacteria
concentration field evolving on the REAL Lac de Madine water mask (the same
OSM outline / grid used by the gazebo `madine` world, so field coordinates
are gazebo world coordinates, ENU, meters, origin at the lake centroid).

Field model (ported from VLMship):
    dc/dt = -div(v c) + D lap(c) + s
    v     = divergence-free wind-driven basin gyre (hydro.circulation)

Interfaces (for steps 2.x / reward / curriculum of the plan):
    /bloom/query   BloomQuery.srv   fluorometer-style point sample + gradient
    /bloom/scan    BloomScan.srv    virtual SICK LMS111: range to the front
                                     (concentration threshold = virtual shore)
    /bloom/reset   std_srvs/Trigger re-initialize the front (curriculum seed)
    /bloom/snapshot std_srvs/Trigger save a heatmap PNG of the current field
    /bloom/field   nav_msgs/OccupancyGrid (visualization, rviz2-ready)
    /bloom/stats   std_msgs/Float32MultiArray [mass, max_c, sim_time]
"""

import json
import os

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy

from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Float32MultiArray
from std_srvs.srv import Trigger

from bloom_interfaces.srv import BloomQuery, BloomScan
from bloom_field.physics import step_masked, cfl_dt, total_mass, circulation


def _bilinear(c, mask, col, row):
    """Bilinear sample of c at fractional grid coords; NaN outside/land."""
    n_rows, n_cols = c.shape
    if not (0.0 <= col <= n_cols - 1 and 0.0 <= row <= n_rows - 1):
        return float('nan')
    c0, r0 = int(np.clip(col, 0, n_cols - 2)), int(np.clip(row, 0, n_rows - 2))
    fc, fr = col - c0, row - r0
    if not (mask[r0, c0] and mask[r0, c0 + 1]
            and mask[r0 + 1, c0] and mask[r0 + 1, c0 + 1]):
        return float('nan')
    v = (c[r0, c0] * (1 - fc) * (1 - fr) + c[r0, c0 + 1] * fc * (1 - fr)
         + c[r0 + 1, c0] * (1 - fc) * fr + c[r0 + 1, c0 + 1] * fc * fr)
    return float(v)


class BloomFieldNode(Node):

    def __init__(self):
        super().__init__('bloom_field')

        # ---------------- parameters ----------------
        self.declare_parameter('dx', 12.556431214805604)   # m/cell (matches madine world)
        self.declare_parameter('D', 0.5)                   # diffusivity m^2/s
        self.declare_parameter('wind_speed', 2.0)          # m/s (field circulation driver)
        self.declare_parameter('wind_dir_deg', 270.0)      # direction wind blows TOWARD
        self.declare_parameter('current_max', 0.15)        # target peak current (m/s)
        self.declare_parameter('dt_field', 2.0)            # field step (sim seconds)
        self.declare_parameter('belt_angle_deg', 25.0)     # front normal direction
        self.declare_parameter('belt_offset_m', 0.0)       # front offset from origin
        self.declare_parameter('belt_sharpness', 0.045)    # 1/m sigmoid width
        self.declare_parameter('noise_amp', 0.15)
        self.declare_parameter('c_max', 1.0)               # normalization (RFU scale later)
        self.declare_parameter('pub_period', 1.0)          # sim seconds between field pubs
        # ---- layout: 'belt' = single sigmoid front | 'patches' = a RANDOM
        # number of closed polygonal bloom patches (closure-tracking task)
        self.declare_parameter('layout', 'belt')
        self.declare_parameter('patch_min', 2)             # random count range
        self.declare_parameter('patch_max', 6)
        self.declare_parameter('patch_r_min', 10.0)        # patch radius range, m
        self.declare_parameter('patch_r_max', 22.0)
        self.declare_parameter('patch_falloff', 12.0)      # boundary softness, m
        self.declare_parameter('patch_zone', 260.0)        # |x| half-extent of the spawn zone
        self.declare_parameter('bg_level', 0.0)            # background concentration level (0 = off)

        self.dx = float(self.get_parameter('dx').value)
        self.D = float(self.get_parameter('D').value)
        self.dt_field = float(self.get_parameter('dt_field').value)
        self.c_max = float(self.get_parameter('c_max').value)

        # ---------------- lake mask ----------------
        data_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'data')
        mask_file = os.path.join(data_dir, 'madine_mask.npy')
        self.mask = np.load(mask_file)
        self.mask = self.mask > 0
        self.H, self.W = self.mask.shape
        self.get_logger().info(
            f'mask {self.W}x{self.H}, water cells {int(self.mask.sum())} '
            f'({self.mask.mean() * 100:.1f}%), dx={self.dx:.3f} m, '
            f'extent {self.W * self.dx:.0f} x {self.H * self.dx:.0f} m')

        # ---------------- flow field (wind gyre) ----------------
        ws = float(self.get_parameter('wind_speed').value)
        wd = float(self.get_parameter('wind_dir_deg').value)
        wd_rad = np.deg2rad(wd)
        wind = (ws * np.cos(wd_rad), ws * np.sin(wd_rad))
        self.u, self.v = circulation(self.mask, self.dx, wind)
        # normalize the gyre to a physical peak speed (the raw torsion-function
        # magnitude scales with lake size; keep it lake-independent)
        cmax = float(self.get_parameter('current_max').value)
        smax = max(float(np.hypot(self.u, self.v).max()), 1e-9)
        self.u *= cmax / smax
        self.v *= cmax / smax
        umax, vmax = float(np.abs(self.u).max()), float(np.abs(self.v).max())
        self.dt_cfl = cfl_dt(self.D, umax, vmax, self.dx)
        self.get_logger().info(
            f'wind {ws:.1f} m/s -> |u|max {umax:.3f}, |v|max {vmax:.3f} m/s, '
            f'CFL dt {self.dt_cfl:.1f} s')

        # ---------------- initial field ----------------
        self.rng = np.random.default_rng()
        self.reset_field()

        # ---------------- state ----------------
        self._sim_acc = 0.0
        self._pub_acc = 0.0
        self._sim_time = 0.0
        self._mass0 = total_mass(self.c, self.dx)

        # ---------------- ROS interfaces ----------------
        self.srv_q = self.create_service(BloomQuery, '/bloom/query', self.cb_query)
        self.srv_s = self.create_service(BloomScan, '/bloom/scan', self.cb_scan)
        self.srv_r = self.create_service(Trigger, '/bloom/reset', self.cb_reset)
        self.srv_p = self.create_service(Trigger, '/bloom/snapshot', self.cb_snapshot)
        self.pub_field = self.create_publisher(
            OccupancyGrid, '/bloom/field',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.pub_stats = self.create_publisher(Float32MultiArray, '/bloom/stats', 10)

        self.timer = self.create_timer(0.1, self.on_timer)
        self.get_logger().info('bloom_field ready: /bloom/query /bloom/scan '
                               '/bloom/reset /bloom/snapshot /bloom/field')

    # ================= world <-> grid =================
    def world_to_grid(self, x, y):
        """world ENU meters -> fractional (col, row); row 0 = north."""
        col = x / self.dx + self.W / 2.0 - 0.5
        row = self.H / 2.0 - 0.5 - y / self.dx
        return col, row

    def grid_centers(self):
        cols = (np.arange(self.W) + 0.5 - self.W / 2.0) * self.dx
        rows = (self.H / 2.0 - 0.5 - np.arange(self.H)) * self.dx
        return cols, rows   # cols: x of each column, rows: y of each row

    # ================= field dynamics =================
    def reset_field(self, randomize=False):
        if str(self.get_parameter('layout').value) == 'patches':
            self._reset_patches()
            return
        ang = float(self.get_parameter('belt_angle_deg').value)
        off = float(self.get_parameter('belt_offset_m').value)
        sharp = float(self.get_parameter('belt_sharpness').value)
        amp = float(self.get_parameter('noise_amp').value)
        if randomize:
            ang += float(self.rng.uniform(-30.0, 30.0))
            off += float(self.rng.uniform(-150.0, 150.0))
        cols, rows = self.grid_centers()
        X, Y = np.meshgrid(cols, rows)
        nx, ny = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
        s = (X - 0.0) * nx + (Y - 0.0) * ny - off       # signed dist along normal
        c = 1.0 / (1.0 + np.exp(-s * sharp))
        if amp > 0.0:
            from scipy.ndimage import gaussian_filter
            noise = gaussian_filter(self.rng.standard_normal(self.mask.shape),
                                    sigma=6.0)
            noise /= max(np.abs(noise).max(), 1e-9)
            c = np.clip(c * (1.0 + amp * noise), 0.0, 1.0)
        self.c = (c * self.mask).astype(np.float64)
        self.get_logger().info(
            f'front re-initialized: angle {ang:.1f} deg, offset {off:.0f} m, '
            f'sharpness {sharp}/m, mass {total_mass(self.c, self.dx):.1f}')

    def _reset_patches(self):
        """a RANDOM number (patch_min..patch_max) of closed irregular convex
        polygons scattered in the central lake; each is a smooth plateau
        (1.0 inside, exponential falloff outside). Boundaries are closed
        curves — the tracking task becomes 'find & encircle the bloom'."""
        from PIL import Image, ImageDraw
        from scipy.ndimage import distance_transform_edt

        k_min = int(self.get_parameter('patch_min').value)
        k_max = int(self.get_parameter('patch_max').value)
        r_min = float(self.get_parameter('patch_r_min').value)
        r_max = float(self.get_parameter('patch_r_max').value)
        falloff = float(self.get_parameter('patch_falloff').value)
        zone = float(self.get_parameter('patch_zone').value)
        k = int(self.rng.integers(k_min, k_max + 1))

        # place patch centers: water, separated, away from land
        centers, radii = [], []
        for _ in range(400):
            if len(centers) >= k:
                break
            cx = float(self.rng.uniform(-zone, zone))
            cy = float(self.rng.uniform(-0.6 * zone, 0.6 * zone))
            r = float(self.rng.uniform(r_min, r_max))
            col = int(cx / self.dx + self.W / 2.0)
            row = int(self.H / 2.0 - cy / self.dx)
            pad = int((r + 3.0 * falloff) / self.dx)      # land clearance
            r0, r1 = row - pad, row + pad
            c0, c1 = col - pad, col + pad
            if r0 < 0 or c0 < 0 or r1 >= self.H or c1 >= self.W:
                continue
            if not self.mask[r0:r1, c0:c1].all():
                continue
            if any(np.hypot(cx - ox, cy - oy) < r + orr + 2.5 * falloff
                   for (ox, oy), orr in zip(centers, radii)):
                continue
            centers.append((cx, cy))
            radii.append(r)

        c = np.zeros(self.mask.shape, dtype=np.float64)
        img = Image.new('L', (self.W, self.H), 0)
        dr = ImageDraw.Draw(img)
        for (cx, cy), r in zip(centers, radii):
            n_v = int(self.rng.integers(6, 10))            # irregular polygon
            ang = np.sort(self.rng.uniform(0, 2 * np.pi, n_v))
            rad = r * (0.65 + 0.35 * self.rng.uniform(size=n_v))
            vx = cx + rad * np.cos(ang)
            vy = cy + rad * np.sin(ang)
            cols = vx / self.dx + self.W / 2.0
            rows = self.H / 2.0 - vy / self.dx
            dr.polygon(list(zip(cols.tolist(), rows.tolist())), fill=1)
        inside = np.asarray(img, dtype=bool)
        dist_m = distance_transform_edt(~inside) * self.dx
        c = np.exp(-dist_m / falloff)
        c[inside] = 1.0
        # realistic background: no hard zeros — baseline + smooth variation
        # + speckle, mimicking background cyanobacteria in a real lake
        bg_level = float(self.get_parameter('bg_level').value)
        if bg_level > 0.0:
            from scipy.ndimage import gaussian_filter
            bg_smooth = gaussian_filter(
                self.rng.standard_normal(self.mask.shape), sigma=20.0)
            bg_smooth /= max(np.abs(bg_smooth).max(), 1e-9)
            bg_speckle = gaussian_filter(
                self.rng.standard_normal(self.mask.shape), sigma=3.0)
            bg_speckle /= max(np.abs(bg_speckle).max(), 1e-9)
            background = np.clip(
                bg_level * (1.0 + 0.4 * bg_smooth + 0.3 * bg_speckle),
                0.0, 1.0)
            c = np.clip(c + background * (1.0 - c), 0.0, 1.0)
        amp = float(self.get_parameter('noise_amp').value)
        if amp > 0.0:
            from scipy.ndimage import gaussian_filter
            noise = gaussian_filter(self.rng.standard_normal(self.mask.shape),
                                    sigma=6.0)
            noise /= max(np.abs(noise).max(), 1e-9)
            c = np.clip(c * (1.0 + amp * noise), 0.0, 1.0)
        self.c = (c * self.mask).astype(np.float64)
        self.get_logger().info(
            f'patches re-initialized: {len(centers)} closed polygons, radii '
            f'[{min(radii):.0f}, {max(radii):.0f}] m, falloff {falloff:.0f} m, '
            f'mass {total_mass(self.c, self.dx):.1f}')

    def on_timer(self):
        now = self.get_clock().now()
        t = now.nanoseconds * 1e-9
        if t <= 0.0:
            return
        if self._sim_time <= 0.0:
            self._sim_time = t
            return
        dt_wall = t - self._sim_time
        self._sim_time = t
        self._sim_acc += dt_wall
        self._pub_acc += dt_wall

        n_steps = 0
        while self._sim_acc >= self.dt_field:
            self._advance(self.dt_field)
            self._sim_acc -= self.dt_field
            n_steps += 1
            if n_steps > 50:      # never spin forever if clock jumps
                self._sim_acc = 0.0
                break

        if self._pub_acc >= float(self.get_parameter('pub_period').value):
            self._pub_acc = 0.0
            self.publish_field()

    def _advance(self, dt):
        # sub-step to satisfy CFL
        sub = int(np.ceil(dt / self.dt_cfl)) if self.dt_cfl > 0 else 1
        sub = max(1, min(sub, 64))
        for _ in range(sub):
            self.c = step_masked(self.c, self.u, self.v, self.mask,
                                 self.D, dt / sub, self.dx)
        # numerics guard: tiny negatives / overshoot
        np.clip(self.c, 0.0, 1.5, out=self.c)
        self.c *= self.mask
        self.pub_stats.publish(Float32MultiArray(data=[
            total_mass(self.c, self.dx), float(self.c.max()), self._sim_time]))

    # ================= services =================
    def cb_query(self, req, res):
        col, row = self.world_to_grid(req.x, req.y)
        val = _bilinear(self.c, self.mask, col, row)
        if np.isnan(val):
            res.in_water = False
            res.concentration = float('nan')
            res.gradient = [float('nan'), float('nan')]
            return res
        d = self.dx * 2.0   # gradient stencil in meters
        gx = (_bilinear(self.c, self.mask, *(self.world_to_grid(req.x + d, req.y))) -
              _bilinear(self.c, self.mask, *(self.world_to_grid(req.x - d, req.y)))) / (2 * d)
        gy = (_bilinear(self.c, self.mask, *(self.world_to_grid(req.x, req.y + d))) -
              _bilinear(self.c, self.mask, *(self.world_to_grid(req.x, req.y - d)))) / (2 * d)
        res.in_water = True
        res.concentration = float(val * self.c_max)
        res.gradient = [float(gx * self.c_max), float(gy * self.c_max)]
        return res

    def cb_scan(self, req, res):
        """vectorized fan scan: march range rings outward, all beams at once;
        the first ring where a beam crosses the threshold fixes its range."""
        n = max(1, int(req.n_beams))
        step_m = max(self.dx * 0.5, 0.5)
        n_steps = int(np.ceil(req.range_max / step_m))
        dists = np.minimum((np.arange(n_steps) + 1.0) * step_m,
                           float(req.range_max))
        if n > 1:
            angles = req.theta + np.linspace(-0.5, 0.5, n) * float(req.fov)
        else:
            angles = np.array([req.theta])
        ranges = np.full(n, float(req.range_max))
        intens = np.zeros(n)
        hit = np.zeros(n, dtype=bool)
        last_vals = np.full(n, np.nan)
        cos_a, sin_a = np.cos(angles), np.sin(angles)
        for d in dists:
            if hit.all():
                break
            xs = req.x + cos_a * d
            ys = req.y + sin_a * d
            col = xs / self.dx + self.W / 2.0 - 0.5
            row = self.H / 2.0 - 0.5 - ys / self.dx
            c0 = np.clip(col.astype(np.int64), 0, self.W - 2)
            r0 = np.clip(row.astype(np.int64), 0, self.H - 2)
            fc, fr = col - c0, row - r0
            m00 = self.mask[r0, c0]
            m01 = self.mask[r0, c0 + 1]
            m10 = self.mask[r0 + 1, c0]
            m11 = self.mask[r0 + 1, c0 + 1]
            valid = ((col >= 0) & (col <= self.W - 1) & (row >= 0)
                     & (row <= self.H - 1) & m00 & m01 & m10 & m11)
            vals = np.where(
                valid,
                (self.c[r0, c0] * (1 - fc) * (1 - fr)
                 + self.c[r0, c0 + 1] * fc * (1 - fr)
                 + self.c[r0 + 1, c0] * (1 - fc) * fr
                 + self.c[r0 + 1, c0 + 1] * fc * fr),
                np.nan)
            np.copyto(last_vals, vals, where=~np.isnan(vals))
            crossing = valid & ~hit & (vals >= req.threshold)
            if crossing.any():
                idx = np.where(crossing)[0]
                ranges[idx] = d
                intens[idx] = vals[idx]
                hit |= crossing
        res.ranges = ranges.tolist()
        res.intensities = np.nan_to_num(last_vals,
                                        nan=0.0).tolist()
        return res

    def cb_reset(self, req, res):
        self.reset_field(randomize=True)
        self._mass0 = total_mass(self.c, self.dx)
        res.success = True
        res.message = 'front re-initialized (randomized)'
        return res

    def cb_snapshot(self, req, res):
        from PIL import Image
        rgb = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        q = np.clip(self.c, 0, 1)
        rgb[..., 0] = (40 + 180 * q)
        rgb[..., 1] = (120 - 80 * q)
        rgb[..., 2] = (170 - 130 * q)
        rgb[~self.mask] = (90, 80, 60)
        path = os.path.expanduser('~/bloom_snapshot.png')
        Image.fromarray(rgb).save(path)
        self.get_logger().info(f'snapshot saved to {path}')
        res.success = True
        res.message = path
        return res

    # ================= visualization =================
    def publish_field(self):
        msg = OccupancyGrid()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        step = max(1, self.W // 256)
        c = self.c[::step, ::step]
        m = self.mask[::step, ::step]
        data = np.full(c.shape, -1, dtype=np.int8)          # land = unknown
        data[m] = np.clip(c[m] * 100.0, 0, 100).astype(np.int8)
        msg.data = np.flipud(data).tobytes()                 # row 0 must be south
        n = c.shape[1]
        msg.info.resolution = self.dx * step
        msg.info.width = n
        msg.info.height = c.shape[0]
        size = n * msg.info.resolution
        msg.info.origin.position.x = -size / 2.0
        msg.info.origin.position.y = -size / 2.0
        self.pub_field.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = BloomFieldNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
