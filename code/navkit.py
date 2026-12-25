"""navkit.py - shared helpers of the Phase 5 CPU baselines (N / C groups, registry v2.1 14.24.1, 14.24.2, 14.25.2).

run_model(): one S-run job. A job function gets (rng, run) and returns a dict with
    ok, reason, metric, value, ref, notes.
Missing package -> blocked(install), missing data -> blocked(data); any other error is raised (the queue records it).
Random problems are drawn from the job seed (P1_SEED, default 777), so a seed repeat is a new problem set.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p3")]
from p3common import finish, make_run, seed  # noqa: E402

DS = Path(os.environ.get("P3_DS", "<data_root>/Physical_AI/datasets"))


def run_model(funcs, notes, prefix, group, extra_args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(funcs))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--max-min", type=float, default=120)
    a = ap.parse_args()
    if a.list or not a.model:
        print(prefix, " ".join(funcs))
        return
    s = seed()
    run = make_run(f"{prefix}_{a.model}", group, "S-run", a.max_min)
    t0 = time.time()
    try:
        r = funcs[a.model](np.random.default_rng(s), run)
    except ImportError as e:
        finish(run, "blocked", f"install: {e}", notes=notes[a.model])
        return
    except FileNotFoundError as e:
        finish(run, "blocked", f"data: {e}", notes=notes[a.model])
        return
    value = float(r["value"])
    ok = bool(r["ok"]) and np.isfinite(value)
    finish(run, "pass" if ok else "fail", r["reason"], r["metric"], round(value, 5), round(float(r["ref"]), 5),
           f"{notes[a.model]}; {r['notes']}; {time.time() - t0:.0f} s CPU")
    print(f"{prefix}_{a.model}: {'pass' if ok else 'fail'}  {r['metric']} = {value:.4g} (reference {r['ref']:.4g})"
          f"  | {r['reason']} | {r['notes']}")


# ------------------------------------------------------------------ grid maps
def rect_map(rng, n=48, k=14, lo=3, hi=11):
    """n x n occupancy grid (True = blocked) with k random rectangles."""
    g = np.zeros((n, n), bool)
    for _ in range(k):
        h, w = rng.integers(lo, hi, 2)
        r, c = rng.integers(0, n - 3, 2)
        g[r:r + h, c:c + w] = True
    return g


def free_cell(rng, g):
    ids = np.argwhere(~g)
    return tuple(int(v) for v in ids[rng.integers(len(ids))])


N8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
SQ2 = 2 ** 0.5


def step_ok(g, a, d):
    """8-connected move from cell a by d: target free and no corner cutting."""
    r, c = a[0] + d[0], a[1] + d[1]
    if not (0 <= r < g.shape[0] and 0 <= c < g.shape[1]) or g[r, c]:
        return False
    return not (d[0] and d[1]) or not (g[a[0], c] or g[r, a[1]])


def octile(a, b):
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(dr, dc) + (SQ2 - 1) * min(dr, dc)


def astar(g, s, t):
    """Grid A* (8-connected, octile heuristic). Returns (cost or inf, path, expansions)."""
    import heapq
    q, best, par, done = [(octile(s, t), 0.0, s)], {s: 0.0}, {s: None}, set()
    while q:
        _, negc, u = heapq.heappop(q)
        if u in done:
            continue
        done.add(u)
        if u == t:
            p = [u]
            while par[p[-1]] is not None:
                p.append(par[p[-1]])
            return best[u], p[::-1], len(done)
        for d in N8:
            if step_ok(g, u, d):
                v = (u[0] + d[0], u[1] + d[1])
                c = best[u] + (SQ2 if d[0] and d[1] else 1.0)
                if c < best.get(v, np.inf) - 1e-12:
                    best[v], par[v] = c, u
                    heapq.heappush(q, (c + octile(v, t), -c, v))     # ties: larger g first
    return np.inf, [], len(done)


# ------------------------------------------------------------------ SO(3)
def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], float)


def so3_exp(w):
    t = np.linalg.norm(w)
    K = skew(w)
    if t < 1e-8:
        return np.eye(3) + K
    return np.eye(3) + np.sin(t) / t * K + (1 - np.cos(t)) / t ** 2 * K @ K


def so3_left_jac(w):
    t = np.linalg.norm(w)
    K = skew(w)
    if t < 1e-6:
        return np.eye(3) + K / 2
    return np.eye(3) + (1 - np.cos(t)) / t ** 2 * K + (t - np.sin(t)) / t ** 3 * K @ K


def rot_angle(R):
    return float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


# ------------------------------------------------------------------ KITTI tracking OXTS / velodyne
def oxts_poses(o):
    """OXTS rows -> (R, p) of the IMU in a local ENU frame (Mercator projection of the KITTI devkit)."""
    er = 6378137.0
    s = np.cos(np.deg2rad(o[0, 0]))
    p = np.c_[s * er * np.deg2rad(o[:, 1]), s * er * np.log(np.tan(np.pi * (90 + o[:, 0]) / 360)), o[:, 2]]
    R = np.stack([rpy_to_R(*r) for r in o[:, 3:6]])
    return R, p - p[0]


def kitti_oxts():
    root = DS / "KITTI_tracking" / "training" / "oxts"
    fs = sorted(root.glob("*.txt"))
    if not fs:
        raise FileNotFoundError(f"no OXTS files under KITTI_tracking/training/oxts")
    return {f.stem: np.loadtxt(f, ndmin=2) for f in fs}


# fallback = the published KITTI raw 2011_09_26 IMU -> velodyne calibration
IMU2VELO = np.array([[9.999976e-01, 7.553071e-04, -2.035826e-03, -8.086759e-01],
                     [-7.854027e-04, 9.998898e-01, -1.482298e-02, 3.195559e-01],
                     [2.024406e-03, 1.482454e-02, 9.998881e-01, -7.997231e-01], [0, 0, 0, 1]])


def imu2velo(seq):
    p = DS / "KITTI_tracking" / "training" / "calib" / f"{seq}.txt"
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.startswith("Tr_imu_velo"):
                T = np.eye(4)
                T[:3] = np.array(ln.replace(":", " ").split()[1:13], float).reshape(3, 4)
                return T, True
    return IMU2VELO, False


def velo_pairs(rng, n=60, gap=2, min_motion=0.5):
    """Random pairs of KITTI tracking scans (gap frames apart) with their OXTS relative pose (source -> target)."""
    vel = DS / "KITTI_tracking" / "training" / "velodyne"
    cand, used = [], []
    for seq, o in kitti_oxts().items():
        R, p = oxts_poses(o)
        T, has = imu2velo(seq)
        used.append(has)
        W = np.tile(np.eye(4), (len(o), 1, 1))
        W[:, :3, :3], W[:, :3, 3] = R, p
        W = W @ np.linalg.inv(T)                                   # velodyne pose in the world
        for i in range(0, len(o) - gap, 5):
            if np.linalg.norm(p[i + gap] - p[i]) >= min_motion:
                fa, fb = vel / seq / f"{i:06d}.bin", vel / seq / f"{i + gap:06d}.bin"
                cand.append((fa, fb, np.linalg.inv(W[i]) @ W[i + gap]))
    out = []
    for k in rng.permutation(len(cand)):
        fa, fb, T = cand[k]
        if fa.exists() and fb.exists():
            out.append((*(np.fromfile(f, np.float32).reshape(-1, 4)[:, :3].astype(np.float64) for f in (fa, fb)), T))
            if len(out) == n:
                break
    if not out:
        raise FileNotFoundError("no scan pairs under KITTI_tracking/training/velodyne")
    return out, all(used)


def voxel_down(p, s):
    k = np.floor(p / s).astype(np.int64)
    _, inv, cnt = np.unique(k, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    return np.stack([np.bincount(inv, p[:, i]) / cnt for i in range(3)], 1)
