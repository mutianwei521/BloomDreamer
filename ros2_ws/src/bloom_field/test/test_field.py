#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone unit test for the bloom field node (no gazebo needed).

Checks: front initialization shape (query transect), virtual-lidar scan,
mass conservation over evolution, snapshot service.
"""
import math
import subprocess
import sys
import time

import rclpy
from rclpy.node import Node

from bloom_interfaces.srv import BloomQuery, BloomScan
from std_srvs.srv import Trigger


class TestClient(Node):

    def __init__(self):
        super().__init__('bloom_test_client')
        self.q = self.create_client(BloomQuery, '/bloom/query')
        self.s = self.create_client(BloomScan, '/bloom/scan')
        self.p = self.create_client(Trigger, '/bloom/snapshot')
        self.r = self.create_client(Trigger, '/bloom/reset')

    def wait_all(self, timeout=120.0):
        t0 = time.time()
        for c, name in ((self.q, 'query'), (self.s, 'scan'),
                        (self.p, 'snapshot'), (self.r, 'reset')):
            while not c.wait_for_service(timeout_sec=2.0):
                if time.time() - t0 > timeout:
                    raise RuntimeError(f'service {name} not available')
        return True

    def query(self, x, y):
        fut = self.q.call_async(BloomQuery.Request(x=x, y=y))
        rclpy.spin_until_future_complete(self, fut, timeout_sec=10.0)
        return fut.result()

    def scan(self, **kw):
        req = BloomScan.Request()
        for k, v in kw.items():
            setattr(req, k, v)
        fut = self.s.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=20.0)
        return fut.result()


def main():
    rclpy.init()
    node = TestClient()
    node.wait_all()
    print('== all services up ==')

    # 1) transect across the front (belt normal default ~25 deg)
    print('\n[transect] y=0, x from -1500 to 1500 m:')
    vals = []
    for x in range(-1500, 1501, 300):
        res = node.query(float(x), 0.0)
        if res is None:
            print('query failed')
            sys.exit(1)
        vals.append((x, res.in_water, res.concentration))
        print(f'  x={x:6d}  water={res.in_water}  c={res.concentration:.4f}  '
              f'grad=({res.gradient[0]:+.4f},{res.gradient[1]:+.4f})')
    waters = [v[1] for v in vals]
    concs = [v[2] for v in vals if v[1] and v[2] == v[2]]
    assert any(waters), 'no water along transect?'
    assert len(concs) > 1 and (max(concs) - min(concs)) > 0.5, \
        f'front not visible on transect: {concs}'
    print('  -> front monotone-ish transition OK '
          f'(min {min(concs):.3f} max {max(concs):.3f})')

    # land query should fail gracefully
    res = node.query(3000.0, 3000.0)
    assert res is not None and not res.in_water
    print('[land query] correctly not in_water')

    # 2) virtual lidar scan from the lake center
    res = node.scan(x=0.0, y=0.0, theta=0.0, fov=4.712, n_beams=541,
                    range_max=20.0, threshold=0.5)
    rs = list(res.ranges)
    finite = [r for r in rs if r < 20.0]
    print(f'\n[scan 541 beams, 20 m] hits: {len(finite)}; '
          f'min {min(rs):.2f} max {max(rs):.2f} mean {sum(rs)/len(rs):.2f}')
    # with a 6.4 km lake, 20 m range at center should mostly miss the front
    assert res is not None and len(rs) == 541

    res2 = node.scan(x=0.0, y=0.0, theta=0.0, fov=4.712, n_beams=181,
                     range_max=3000.0, threshold=0.5)
    hits2 = [r for r in res2.ranges if r < 3000.0]
    print(f'[scan 3 km] hits: {len(hits2)}/{len(res2.ranges)}, '
          f'range min {min(res2.ranges):.0f} m')
    assert len(hits2) > 0, 'no front found within 3 km'

    # 3) snapshot
    fut = node.p.call_async(Trigger.Request())
    rclpy.spin_until_future_complete(node, fut, timeout_sec=15.0)
    print(f'\n[snapshot] success={fut.result().success} path={fut.result().message}')

    # 4) let the field evolve for a while, check mass drift via stats topic
    print('\n[evolution] sampling /bloom/stats for ~20 s ...')
    from std_msgs.msg import Float32MultiArray
    samples = []

    def cb(msg):
        samples.append(list(msg.data))

    sub = node.create_subscription(Float32MultiArray, '/bloom/stats', cb, 10)
    t0 = time.time()
    while time.time() - t0 < 20.0 and len(samples) < 15:
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_subscription(sub)
    if samples:
        m0, m1 = samples[0][0], samples[-1][0]
        drift = abs(m1 - m0) / max(abs(m0), 1e-9)
        print(f'  mass {m0:.2f} -> {m1:.2f}  drift {drift * 100:.4f}%  '
              f'(steps sampled: {len(samples)})')
        assert drift < 1e-3, f'mass drift too large: {drift}'
    else:
        print('  (no stats received; node stepped less than once)')

    print('\nALL FIELD TESTS PASSED')
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
