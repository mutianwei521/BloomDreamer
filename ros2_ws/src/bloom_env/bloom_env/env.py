# -*- coding: utf-8 -*-
"""env.py — Gym-style environment for bloom-front tracking on the madine world.

Pipeline (all verified topics):
    observation  = /bloom/scan   virtual front lidar (paper: SICK LMS111 role)
                 + body velocities u, v, w (finite-diff of the ground-truth
                   world pose + Gaussian noise; paper: noisy odometry)
                 + signed front deviation d (forward beam, sign from the
                   local fluorometer sample)
    action       = [left, right] in [-1, 1] -> /wamv/thrusters/*/thrust
    reward       = reward.py (paper Appendix B, d := front distance)
    termination  = collision (/vrx/contacts) | |d| too large | step cap
    reset        = /bloom/reset (new front) + curriculum spawn + teleport
                   via the gz set_pose service

Assumes the stack from scripts/run_integration_test.sh is running
(madine world headless + bloom_field + world-pose bridge).
"""

import math
import subprocess

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from rosgraph_msgs.msg import Clock
from std_msgs.msg import Float64
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage
from geometry_msgs.msg import Pose
from ros_gz_interfaces.msg import Contacts

from bloom_interfaces.srv import BloomQuery, BloomScan

from bloom_env.reward import reward_step, reward_collision
from bloom_env.curriculum import Curriculum


def _yaw(x, y, z, w):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class BloomFrontEnv(Node):

    def __init__(self, *, total_curriculum_steps: int = 1_000_000, **cfg):
        super().__init__('bloom_front_env')
        # ---- config ----
        self.control_hz = cfg.get('control_hz', 12.0)
        self.vt = cfg.get('vt', 1.0)
        self.target_d = cfg.get('target_d', 0.0)
        self.d_scale = cfg.get('d_scale', 4.0)   # reward length scale (m);
        self.obs_c = cfg.get('obs_c', False)      # append fluorometer channel
        # 4 m ~ the sampling band; the paper used a 10 m shore stand-off
        self.n_beams = cfg.get('n_beams', 541)
        self.fov = math.radians(cfg.get('fov_deg', 270.0))
        self.range_max = cfg.get('range_max', 20.0)
        self.threshold = cfg.get('threshold', 0.5)
        self.thrust_scale = cfg.get('thrust_scale', 300.0)
        self.vel_noise = cfg.get('vel_noise', 0.05)
        self.max_steps = cfg.get('max_steps', 500)
        self.max_dev = cfg.get('max_dev_terminate', 60.0)
        self.max_collision_pen = cfg.get('collision_pen', -10.0)
        self.world = cfg.get('world', 'madine')
        self.front_finder = cfg.get('front_finder', 'belt')
        # 'belt'    — bisection along +X at y=0 (single sigmoid front)
        # 'generic' — random in/out sample pair + segment bisection; works
        #             for ANY field topology (closed bloom patches)
        self.d_mode = cfg.get('d_mode', 'forward')
        self.w_pen = cfg.get('w_pen', 0.0)   # yaw-rate penalty (anti-spin)
        self.obs_heading = cfg.get('obs_heading', False)
        # append (sin yaw, cos yaw) to the observation — the anti-spin
        # cure at the perception level: self-rotation becomes visible
        self.circ_bonus = cfg.get('circ_bonus', 0.0)
        # closure reward, DENSE form: per-step reward proportional to the
        # angular progress around the nearest patch centroid (within the
        # |d|<=8 m band). A sparse per-lap spike is invisible inside the
        # 15-step imagination window; a dense rate is what dreams can see.
        # circ_bonus is interpreted as reward per RADIAN (≈ 2*pi*bonus/lap)
        self.u_floor = cfg.get('u_floor', 0.0)
        # extra penalty when surge u stays below this (anti-linger crawl)
        self._circ_angle = 0.0
        self._circ_patch = None            # which patch center we track
        self._circ_pending = 0             # completed laps since episode start
        self._visited_patches = []         # centroids of COMPLETED patches
        self.patrol_mode = cfg.get('patrol_mode', False)
        # when True: after completing a lap, the dense reward for that patch
        # drops to zero and the boat is incentivized to seek the NEXT
        # unvisited patch (multi-patch patrol behavior)
        # 'forward' — signed distance along the heading beam (belt layout:
        #             the front always lies ahead)
        # 'nearest' — distance to the NEAREST boundary hit in the whole scan
        #             fan (closed patches: while circling, the boundary is
        #             lateral/behind, never straight ahead)

        self.curriculum = Curriculum(total_steps=total_curriculum_steps)
        self.rng = np.random.default_rng()

        # ---- interfaces ----
        self.pub_tl = self.create_publisher(Float64, '/wamv/thrusters/left/thrust', 5)
        self.pub_tr = self.create_publisher(Float64, '/wamv/thrusters/right/thrust', 5)
        qos_v = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                           durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(Clock, '/clock', self._cb_clock, qos_v)
        self.create_subscription(TFMessage, '/bloom/wamv/pose', self._cb_pose, qos_v)
        self.create_subscription(Contacts, '/vrx/contacts', self._cb_contacts, qos_v)
        self.cli_scan = self.create_client(BloomScan, '/bloom/scan')
        self.cli_query = self.create_client(BloomQuery, '/bloom/query')
        self.cli_reset = self.create_client(Trigger, '/bloom/reset')

        # ---- state ----
        self.sim_time = -1.0
        self.pose = None            # (x, y, yaw)
        self.contact_now = False
        self._prev = None           # (t, x, y, yaw) for velocity estimate
        self._vel = (0.0, 0.0, 0.0)
        self._steps = 0

    # ================= callbacks =================
    def _cb_clock(self, msg):
        t = msg.clock.sec + msg.clock.nanosec * 1e-9
        if t > 0:
            self.sim_time = t

    def _cb_pose(self, msg):
        if not msg.transforms:
            return
        tr = msg.transforms[0].transform
        self.pose = (tr.translation.x, tr.translation.y,
                     _yaw(tr.rotation.x, tr.rotation.y,
                          tr.rotation.z, tr.rotation.w))

    def _cb_contacts(self, msg):
        # field is 'contacts' in current ros_gz_interfaces (older msgs used
        # 'contact'); this callback only fires on real contact events
        self.contact_now = len(getattr(msg, 'contacts',
                                      getattr(msg, 'contact', []))) > 0

    # ================= helpers =================
    def spin(self, seconds: float):
        end = self.get_clock().now().nanoseconds * 1e-9 + seconds
        while self.get_clock().now().nanoseconds * 1e-9 < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def wait_sim(self, dt: float, timeout: float = 30.0):
        t0 = self.sim_time
        wall0 = self.get_clock().now().nanoseconds * 1e-9
        while self.sim_time < 0 or (self.sim_time - t0) < dt:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.get_clock().now().nanoseconds * 1e-9 - wall0 > timeout:
                return False
        return True

    def _call(self, client, req, timeout=15.0):
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f'service for {client.srv_name} unavailable')
        fut = client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        return fut.result()

    def query(self, x, y):
        return self._call(self.cli_query, BloomQuery.Request(x=x, y=y))

    def scan(self, x, y, theta):
        req = BloomScan.Request(x=x, y=y, theta=theta, fov=self.fov,
                                n_beams=self.n_beams,
                                range_max=self.range_max,
                                threshold=self.threshold)
        return self._call(self.cli_scan, req)

    def _update_velocity(self):
        """noisy body-frame (u, v, w) by finite-differencing the world pose"""
        if self.pose is None or self._prev is None:
            return
        t0, x0, y0, th0 = self._prev
        t1 = self.sim_time
        if t1 <= t0:
            return
        x, y, th = self.pose
        dt = t1 - t0
        vx, vy = (x - x0) / dt, (y - y0) / dt
        dth = (th - th0 + math.pi) % (2 * math.pi) - math.pi
        c, s = math.cos(th), math.sin(th)
        u = c * vx + s * vy            # forward
        v = -s * vx + c * vy           # lateral (starboard +)
        w = dth / dt                   # yaw rate
        n = self.vel_noise
        self._vel = (u + self.rng.normal(0, n),
                     v + self.rng.normal(0, n),
                     w + self.rng.normal(0, n * 3))

    # ================= front geometry (for spawning) =================
    def _find_front_point(self):
        """bisection along +X at y=0 for the threshold crossing near origin"""
        if self.front_finder == 'generic':
            return self._find_front_point_generic()
        lo, hi = -1500.0, 1500.0
        r_lo = self.query(lo, 0.0)
        if r_lo is None or not r_lo.in_water:
            for probe in (-800.0, 0.0, 800.0):
                r = self.query(probe, 0.0)
                if r is not None and r.in_water and r.concentration < self.threshold:
                    lo = probe
                    break
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            r = self.query(mid, 0.0)
            if r is None or not r.in_water:
                break
            if r.concentration < self.threshold:
                lo = mid
            else:
                hi = mid
        x_f = 0.5 * (lo + hi)
        r = self.query(x_f, 0.0)
        gx, gy = (r.gradient if r is not None and r.in_water else (1.0, 0.0))
        gnorm = math.hypot(gx, gy) or 1.0
        nx, ny = gx / gnorm, gy / gnorm          # points into the bloom
        # tangent so that the bloom lies on the starboard side (paper: right)
        tx, ty = -ny, -nx
        if False:
            tx, ty = ny, nx
        return (x_f, 0.0), math.atan2(ty, tx)

    def _find_front_point_generic(self):
        """topology-agnostic boundary point: sample points in the central
        zone until one lands inside the bloom and one outside, then bisect
        the segment between them. Works for closed patches."""
        for _ in range(40):
            p_in = p_out = None
            pts = self.rng.uniform(-1.0, 1.0, (32, 2)) * np.array([240.0, 140.0])
            for px, py in pts:
                r = self.query(float(px), float(py))
                if r is None or not r.in_water or r.concentration != r.concentration:
                    continue
                if r.concentration >= self.threshold and p_in is None:
                    p_in = np.array([px, py])
                if r.concentration < self.threshold and p_out is None:
                    p_out = np.array([px, py])
                if p_in is not None and p_out is not None:
                    break
            if p_in is None or p_out is None:
                continue
            a, b = p_in.astype(float), p_out.astype(float)
            for _ in range(24):
                m = 0.5 * (a + b)
                r = self.query(float(m[0]), float(m[1]))
                if r is None or not r.in_water:
                    break
                if r.concentration >= self.threshold:
                    a = m
                else:
                    b = m
            mid = 0.5 * (a + b)
            r = self.query(float(mid[0]), float(mid[1]))
            if r is None or not r.in_water:
                continue
            gx, gy = r.gradient
            gn = math.hypot(gx, gy)
            if gn < 1e-4:
                continue
            nx, ny = gx / gn, gy / gn
            tx, ty = -ny, -nx          # bloom on starboard, as the belt finder
            return (float(mid[0]), float(mid[1])), math.atan2(ty, tx)
        raise RuntimeError('generic front finder failed to locate a boundary')

    def _teleport(self, x, y, yaw):
        qz, qw = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
        req = (f'name: "wamv" '
               f'position {{ x: {x} y: {y} z: 0.3 }} '
               f'orientation {{ z: {qz} w: {qw} }}')
        cmd = ['gz', 'service', '-s', f'/world/{self.world}/set_pose',
               '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean',
               '--timeout', '5000', '--req', req]
        try:
            subprocess.run(cmd, capture_output=True, timeout=10.0, check=False)
        except Exception as exc:              # noqa: BLE001
            self.get_logger().warning(f'teleport failed: {exc}')
        # best effort: stop residual motion (service exists on gz-sim 8)
        for svc, vals in (('set_linear_velocity', 'x: 0 y: 0 z: 0'),
                          ('set_angular_velocity', 'x: 0 y: 0 z: 0')):
            try:
                subprocess.run(
                    ['gz', 'service', '-s', f'/world/{self.world}/{svc}',
                     '--reqtype', 'gz.msgs.Vector3d', '--reptype', 'gz.msgs.Boolean',
                     '--timeout', '3000', '--req', vals],
                    capture_output=True, timeout=6.0, check=False)
            except Exception:                 # noqa: BLE001
                pass

    # ================= gym API =================
    def observation(self, scan_res, d_signed):
        ranges = np.asarray(scan_res.ranges, dtype=np.float32) / self.range_max
        u, v, w = self._vel
        parts = [
            np.clip(ranges, 0.0, 1.0),
            np.clip(np.array([u, v, w], dtype=np.float32) / 2.0, -1.0, 1.0),
            np.array([np.clip(d_signed / 20.0, -1.0, 1.0)], dtype=np.float32),
        ]
        if self.obs_heading:
            # absolute heading (sin, cos): makes self-rotation VISIBLE to the
            # world model / actor instead of only penalized in the reward
            yaw = self.pose[2] if self.pose is not None else 0.0
            parts.append(np.array([math.sin(yaw), math.cos(yaw)],
                                  dtype=np.float32))
        if self.obs_c:
            # onboard fluorometer concentration (boundary magnitude signal)
            c = getattr(self, '_c_local', 0.0)
            parts.append(np.array([0.0 if c != c else float(c)],
                                  dtype=np.float32))
        obs = np.concatenate(parts)
        return obs

    def reset(self):
        res = self._call(self.cli_reset, Trigger.Request())
        self.get_logger().info(f'field reset: {res.message if res else "?"}')
        self.spin(0.3)

        (fx, fy), tangent = self._find_front_point()
        pert = self.curriculum.sample(self.rng)
        nx, ny = math.cos(tangent + math.pi / 2), math.sin(tangent + math.pi / 2)
        sx = fx + nx * pert['normal_offset_m']
        sy = fy + ny * pert['normal_offset_m']
        yaw = tangent + pert['heading_offset_rad']
        self._teleport(sx, sy, yaw)

        self._steps = 0
        self.contact_now = False
        self._prev = None
        self._vel = (0.0, 0.0, 0.0)
        self._circ_angle = 0.0
        self._visited_patches = []
        self._circ_patch = None
        self.pub_tl.publish(Float64(data=0.0))
        self.pub_tr.publish(Float64(data=0.0))
        self.wait_sim(1.0)                       # let it settle a moment
        if self.pose is None:                    # provoke a dynamic_pose msg
            self.pub_tl.publish(Float64(data=30.0))
            self.pub_tr.publish(Float64(data=30.0))
            self.wait_sim(1.0)
            self.pub_tl.publish(Float64(data=0.0))
            self.pub_tr.publish(Float64(data=0.0))
        if self.pose is None:
            raise RuntimeError(
                'no wamv pose received on /bloom/wamv/pose — is the world '
                'and the dynamic_pose bridge running?')
        self._prev = (self.sim_time, *self.pose)
        self.get_logger().info(
            f"episode start: spawn ({sx:.1f}, {sy:.1f}) yaw {math.degrees(yaw):.0f} deg, "
            f"front at ({fx:.1f}, {fy:.1f}), curriculum mu={pert['mu']:.2f}")

        scan = self.scan(*self.pose[:2], self.pose[2])
        qres = self.query(self.pose[0], self.pose[1])
        c_local = qres.concentration if qres and qres.in_water else float('nan')
        self._c_local = c_local
        d_signed = self._forward_d(scan, c_local)
        return self.observation(scan, d_signed)

    def _forward_d(self, scan_res, c_local):
        """signed distance to the front along the heading (forward beam)"""
        ranges = np.asarray(scan_res.ranges)
        side = 1.0 if c_local >= self.threshold else -1.0
        if self.d_mode == 'nearest':
            hit = ranges < self.range_max - 1e-6
            if hit.any():
                return side * float(ranges[hit].min())
            return side * self.range_max
        mid = len(ranges) // 2
        d = float(np.median(ranges[mid - 2: mid + 3]))   # stable center beam
        if d >= self.range_max:                # front not visible ahead
            return side * self.range_max
        return side * d

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.pub_tl.publish(Float64(data=float(action[0] * self.thrust_scale)))
        self.pub_tr.publish(Float64(data=float(action[1] * self.thrust_scale)))

        ok = self.wait_sim(1.0 / self.control_hz)
        rclpy.spin_once(self, timeout_sec=0.02)
        self._steps += 1

        x, y, yaw = self.pose
        scan = self.scan(x, y, yaw)
        qres = self.query(x, y)
        c_local = qres.concentration if qres and qres.in_water else float('nan')
        self._c_local = c_local
        self._update_velocity()
        self._prev = (self.sim_time, x, y, yaw)

        d_signed = self._forward_d(scan, c_local)
        info = reward_step(self._vel[0], d_signed, vt=self.vt,
                           target_d=self.target_d, d_scale=self.d_scale)
        if self.w_pen:            # anti-spin shaping: penalize yaw rate
            info['reward'] -= self.w_pen * abs(self._vel[2])
        if self.u_floor:          # anti-linger: punish crawling below u_floor
            u = self._vel[0]
            if u < self.u_floor:
                info['reward'] -= self.u_floor * (self.u_floor - u)
        if self.circ_bonus:
            self._update_circum(x, y, info)
        info['c_local'] = c_local
        info['pose'] = (x, y, yaw)
        info['sim_time'] = self.sim_time
        info['timeout'] = not ok

        done = False
        if self.contact_now:
            info['reward'] = reward_collision(info['reward'], self.max_collision_pen)
            info['collision'] = True
            done = True
        if abs(d_signed) > self.max_dev:
            info['lost_front'] = True
            done = True
        truncated = self._steps >= self.max_steps
        return self.observation(scan, d_signed), float(info['reward']), done, truncated, info

    def _update_circum(self, x, y, info):
        """privileged closure tracker with MULTI-PATCH PATROL support.
        Finds the nearest UNVISITED patch center (when patrol_mode is on),
        accumulates angular progress around it, pays dense reward per
        radian. When a lap completes, the patch is marked visited and the
        agent must find the NEXT unvisited patch to continue earning."""
        best, best_c = None, -1.0
        for r in (12.0, 20.0, 30.0, 50.0):
            for k in range(16):
                a = 2 * math.pi * k / 16
                px, py = x + r * math.cos(a), y + r * math.sin(a)
                q = self.query(px, py)
                if q and q.in_water and q.concentration == q.concentration:
                    if q.concentration > best_c:
                        best_c, best = q.concentration, (px, py)
            if best is not None and best_c >= self.threshold:
                break
        if best is None:
            return
        # ---- patrol logic: check if this patch is already visited ----
        if self.patrol_mode:
            visited = False
            for vp in self._visited_patches:
                if math.hypot(best[0] - vp[0], best[1] - vp[1]) < 20.0:
                    visited = True
                    break
            if visited:
                # this patch is done — no reward here, agent must move on.
                # The boat still gets standard distance/speed rewards for
                # navigating AWAY (the front deviation penalty drops as it
                # leaves), so moving toward a new patch is indirectly
                # incentivized through the u_floor anti-crawl penalty.
                return
        if self._circ_patch is not None:
            d_patch = math.hypot(best[0] - self._circ_patch[0],
                                 best[1] - self._circ_patch[1])
            if d_patch > 15.0:
                # jumped to a different patch: reset the lap tracker
                self._circ_angle = 0.0
        self._circ_patch = best
        q_here = self.query(x, y)
        d_here = abs(self._forward_d(
            self.scan(x, y, self.pose[2]),
            q_here.concentration if q_here and q_here.in_water
            else float('nan')))
        if d_here <= 8.0:
            ang = math.atan2(y - best[1], x - best[0])
            da = (ang - self._circ_angle + math.pi) % (2 * math.pi) - math.pi
            da_sane = da if abs(da) < 0.35 else 0.0    # skip teleport spikes
            # dense per-step angular-progress reward (visible to dreams)
            info['reward'] += self.circ_bonus * abs(da_sane)
            self._circ_angle += da_sane
            if abs(self._circ_angle) >= 2 * math.pi:
                info['lap'] = True
                self._circ_angle = 0.0
                if self.patrol_mode and self._circ_patch is not None:
                    self._visited_patches.append(self._circ_patch)
                    info['patch_completed'] = len(self._visited_patches)

    def close(self):
        self.pub_tl.publish(Float64(data=0.0))
        self.pub_tr.publish(Float64(data=0.0))
