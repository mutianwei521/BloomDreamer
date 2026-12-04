#!/usr/bin/env python3
"""make_v5.py — patch eval_hier.py (v4) into v5 with patch progression."""
import io

src = io.open(r'D:\usv_staging\eval_hier.py', encoding='utf-8').read()

subs = [
    (
        "    OFFSET_DIST = 11.0    # mean min-beam distance (m) confirming standoff",
        """    OFFSET_DIST = 11.0    # mean min-beam distance (m) confirming standoff
    WRAP_STEPS = 700       # CIRCLE steps per patch before progressing
    MIN_REMAIN = 550       # don't start a new patch wrap without this"""
    ),
    (
        "        last_anchor = -10_000   # cooldown between corrective transits",
        """        last_anchor = -10_000   # cooldown between corrective transits
        wrap_centers = []      # patch centers already wrapped
        circle_since = 0       # CIRCLE steps since last anchor"""
    ),
    (
        """            else:  # TRANSIT
                blind = 0
                dx, dy = target[0] - px, target[1] - py
                if math.hypot(dx, dy) < 6.0 or min_beam < 0.6:
                    state = CIRCLE
                    contact.clear()
                    beam_hist.clear()
                    print(f'  [ep {ep}] anchored at t={t} -> CIRCLE',
                          flush=True)
                    a = actor_action()""",
        """            else:  # TRANSIT
                blind = 0
                dx, dy = target[0] - px, target[1] - py
                if t % 100 == 0:   # advection: refresh target en route
                    tgt2 = find_bloom_cell(px, py)
                    if tgt2 is not None:
                        target = tgt2
                if math.hypot(dx, dy) < 6.0 or min_beam < 0.6:
                    state = CIRCLE
                    contact.clear()
                    beam_hist.clear()
                    circle_since = 0
                    print(f'  [ep {ep}] anchored at t={t} -> CIRCLE',
                          flush=True)
                    a = actor_action()"""
    ),
    (
        """                a = actor_action()
            else:  # TRANSIT""",
        """                elif (circle_since >= WRAP_STEPS
                        and args.steps - t > MIN_REMAIN):
                    nxt = find_next_patch(px, py)
                    if nxt is not None:
                        state = TRANSIT
                        target = nxt
                        wrap_centers.append((px, py))
                        print(f'  [ep {ep}] patch wrapped at t={t}'
                              f' -> NEXT PATCH', flush=True)
                a = actor_action()
            else:  # TRANSIT"""
    ),
    (
        """            c_now = info.get('c_local', 0.0)""",
        """            if state == CIRCLE:
                circle_since += 1
            c_now = info.get('c_local', 0.0)"""
    ),
    (
        """        while not done and t < args.steps:""",
        """        def patch_size(cx, cy):
            n = 0
            for rr in (8, 16, 24, 32):
                for k in range(max(8, int(rr))):
                    a2 = 2 * math.pi * k / max(8, int(rr))
                    q = env.query(cx + rr * math.cos(a2),
                                  cy + rr * math.sin(a2))
                    if q and q.in_water and q.concentration >= env.threshold:
                        n += 1
            return n

        def find_next_patch(px, py):
            best, best_score = None, -1.0
            for r in (25, 50, 80, 120, 170, 220, 250):
                for k in range(24):
                    a2 = 2 * math.pi * k / 24
                    qx = px + r * math.cos(a2)
                    qy = py + r * math.sin(a2)
                    q = env.query(qx, qy)
                    if not (q and q.in_water
                            and q.concentration >= env.threshold):
                        continue
                    if any(math.hypot(qx - wx, qy - wy) < 55.0
                           for wx, wy in wrap_centers):
                        continue
                    size = patch_size(qx, qy)
                    if size < 4:
                        continue
                    score = size / (1.0 + r / 60.0)
                    if score > best_score:
                        best_score = score
                        best = (qx, qy)
                if best is not None and r >= 50:
                    return best
            return best

        while not done and t < args.steps:"""
    ),
    (
        "default='/root/dual_rssm_data/stat_hier_v4.npz'",
        "default='/root/dual_rssm_data/stat_hier_v5.npz'"
    ),
]

for old, new in subs:
    if old not in src:
        raise SystemExit('PATTERN NOT FOUND:\n' + old[:80])
    src = src.replace(old, new, 1)

io.open(r'D:\usv_staging\eval_hier.py', 'w', encoding='utf-8').write(src)
print('V5_PATCHED OK')
