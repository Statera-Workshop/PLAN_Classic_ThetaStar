"""nb_plan.py - Phase 5 planning baselines (non-learning, CPU), first-pass check (S-run).

    python p5/nb_plan.py --model hybrid_astar      # hybrid_astar dstar_lite theta_star ompl cbs orca
Problems are generated here from the seed; every returned plan is re-checked by separate code (collision, curvature,
conflicts), and a plan that fails the re-check counts as a failure.

hybrid_astar  100 maps 20 x 20 m with 7 random boxes, start and goal pose, 2 m minimum turning radius.
              Metric: planning success. Reference: success of the direct Dubins curve without any search.
dstar_lite    100 maps 48 x 48; the obstacles are unknown and seen within 5 cells while the robot moves.
              Metric: vertices expanded by D* Lite / vertices expanded by A* from scratch at the same replans
              (reference 1.0). Pass: below 1.0 and the same path cost as A* at every replan.
theta_star    200 maps 48 x 48. Metric: mean path length / 8-connected grid A* length (reference 1.0).
              Pass: below 1.0, every solvable map solved, every segment collision-free.
ompl          100 problems, planar 6-joint arm between 5 circular obstacles, OMPL RRT-Connect (official wheel), 5 s.
              Metric: planning success. Reference: success of the straight joint-space line.
cbs           100 problems, 8 agents on a 12 x 12 grid with 15 % blocked cells, sum-of-costs optimal CBS,
              at most 5000 constraint-tree nodes. Metric: solved and conflict-free. Reference: independent shortest
              paths without coordination are conflict-free.
orca          40 scenes, 16 disc agents exchanging places on a perturbed circle. Metric: scenes in which every agent
              arrives without a collision. Reference: the same with straight preferred velocities.
"""
import heapq
import itertools
import math

import numpy as np

from navkit import N8, SQ2, astar, free_cell, octile, rect_map, run_model, step_ok

NOTES = {
    "hybrid_astar": "Hybrid A* (Dolgov et al. 2010): own Python implementation, 0.5 m / 5 deg lattice, 5 steering "
                    "values, forward and reverse, obstacle-aware 2D distance heuristic, analytic Dubins expansion; no "
                    "path smoothing (not the Nav2 Smac planner)",
    "dstar_lite": "D* Lite (Koenig & Likhachev 2002), optimised version with key modifier, own Python implementation",
    "theta_star": "Theta* (Nash et al. 2007), basic version with grid line-of-sight, own Python implementation",
    "ompl": "OMPL (Sucan et al. 2012), official Python wheel, RRT-Connect, no path simplification",
    "cbs": "Conflict-Based Search (Sharon et al. 2015), vertex and edge conflicts, space-time A*, own Python "
           "implementation without the later improvements (no bypass, no conflict prioritisation)",
    "orca": "ORCA (van den Berg et al. 2011), own Python port of the 2D linear programs, horizon 4 s, no static "
            "obstacles",
}


# ================================================================== Dubins + Hybrid A*
def mod2pi(a):
    return a % (2 * math.pi)


def dubins(q0, q1, R):
    """Shortest Dubins word: (length, [(type, length in radius units) x 3]) or None."""
    dx, dy = (q1[0] - q0[0]) / R, (q1[1] - q0[1]) / R
    d, th = math.hypot(dx, dy), math.atan2(dy, dx)
    a, b = mod2pi(q0[2] - th), mod2pi(q1[2] - th)
    sa, sb, ca, cb, cab = math.sin(a), math.sin(b), math.cos(a), math.cos(b), math.cos(a - b)
    W = []
    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if p2 >= 0:
        t = math.atan2(cb - ca, d + sa - sb)
        W.append(("LSL", mod2pi(-a + t), math.sqrt(p2), mod2pi(b - t)))
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if p2 >= 0:
        t = math.atan2(ca - cb, d - sa + sb)
        W.append(("RSR", mod2pi(a - t), math.sqrt(p2), mod2pi(-b + t)))
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        t = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2, p)
        W.append(("LSR", mod2pi(-a + t), p, mod2pi(-mod2pi(b) + t)))
    p2 = -2 + d * d + 2 * cab - 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        t = math.atan2(ca + cb, d - sa - sb) - math.atan2(2, p)
        W.append(("RSL", mod2pi(a - t), p, mod2pi(b - t)))
    x = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8
    if abs(x) <= 1:
        p = mod2pi(2 * math.pi - math.acos(x))
        t = mod2pi(a - math.atan2(ca - cb, d - sa + sb) + p / 2)
        W.append(("RLR", t, p, mod2pi(a - b - t + p)))
    x = (6 - d * d + 2 * cab + 2 * d * (sb - sa)) / 8
    if abs(x) <= 1:
        p = mod2pi(2 * math.pi - math.acos(x))
        t = mod2pi(-a - math.atan2(ca - cb, d + sa - sb) + p / 2)
        W.append(("LRL", t, p, mod2pi(mod2pi(b) - a - t + p)))
    for w in sorted(W, key=lambda w: w[1] + w[2] + w[3]):
        pts = sample_word(q0, w, R, 0.1)
        e = pts[-1]
        if math.hypot(e[0] - q1[0], e[1] - q1[1]) < 1e-3 and abs(math.sin((e[2] - q1[2]) / 2)) < 1e-3:
            return (w[1] + w[2] + w[3]) * R, pts                     # words are verified by integration
    return None


def arc(q, k, s):
    """Pose after driving signed distance s with curvature k."""
    x, y, t = q
    if abs(k) < 1e-9:
        return x + s * math.cos(t), y + s * math.sin(t), t
    t2 = t + k * s
    return x + (math.sin(t2) - math.sin(t)) / k, y - (math.cos(t2) - math.cos(t)) / k, t2


def sample_word(q, w, R, ds):
    pts = [q]
    for c, L in zip(w[0], w[1:]):
        k, L = {"L": 1 / R, "R": -1 / R, "S": 0.0}[c], L * R
        n = max(1, int(math.ceil(L / ds)))
        q0 = pts[-1]
        pts += [arc(q0, k, L * (i + 1) / n) for i in range(n)]
    return pts


SIZE, RES, RMIN, CAR = 20.0, 0.25, 2.0, ((0.0, 0.55), (0.6, 0.55), (1.2, 0.55))   # CAR: disc offsets / radii


class Clearance:
    def __init__(self, g):
        from scipy.ndimage import distance_transform_edt
        self.d = distance_transform_edt(np.pad(~g, 1, constant_values=False)) * RES

        self.rows, self.n = self.d.tolist(), self.d.shape[0]             # plain lists: faster for a few poses

    def free(self, pts):
        if len(pts) <= 40:
            n, D = self.n, self.rows
            for x, y, t in pts:
                c, s = math.cos(t), math.sin(t)
                for off, r in CAR:
                    i, j = math.floor((y + off * s) / RES) + 1, math.floor((x + off * c) / RES) + 1
                    if i < 0 or j < 0 or i >= n or j >= n or D[i][j] < r + RES:
                        return False
            return True
        p = np.asarray(pts, float)
        for off, r in CAR:
            x, y = p[:, 0] + off * np.cos(p[:, 2]), p[:, 1] + off * np.sin(p[:, 2])
            i, j = np.floor(y / RES).astype(int) + 1, np.floor(x / RES).astype(int) + 1
            n = self.d.shape[0]
            if (i < 0).any() or (j < 0).any() or (i >= n).any() or (j >= n).any():
                return False
            if (self.d[i, j] < r + RES).any():                      # one cell of margin for the cell-centre distance
                return False
        return True


def exact_free(boxes, pts):
    """Independent check against the box geometry (no grid)."""
    p = np.asarray(pts, float)
    for off, r in CAR:
        x, y = p[:, 0] + off * np.cos(p[:, 2]), p[:, 1] + off * np.sin(p[:, 2])
        if (x < r).any() or (y < r).any() or (x > SIZE - r).any() or (y > SIZE - r).any():
            return False
        for x0, y0, x1, y1 in boxes:
            if (np.hypot(np.maximum(np.maximum(x0 - x, x - x1), 0), np.maximum(np.maximum(y0 - y, y - y1), 0))
                    < r).any():
                return False
    return True


def hybrid_astar(clr, s, t, max_exp=20000):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    n = clr.d.shape[0]
    ok = clr.d >= CAR[0][1]
    idx = np.arange(n * n).reshape(n, n)
    A, B, C = [], [], []
    for dr, dc, w in ((0, 1, 1), (1, 0, 1), (1, 1, SQ2), (1, -1, SQ2)):
        a = idx[:n - dr, max(0, -dc):n - max(0, dc)]
        b = idx[dr:, max(0, dc):n + min(0, dc)]
        m = ok.ravel()[a] & ok.ravel()[b]
        A.append(a[m]), B.append(b[m]), C.append(np.full(m.sum(), w * RES))
    G = coo_matrix((np.concatenate(C), (np.concatenate(A), np.concatenate(B))), (n * n, n * n)).tocsr()
    cell = lambda q: (int(q[1] / RES) + 1, int(q[0] / RES) + 1)
    h2 = dijkstra(G, directed=False, indices=idx[cell(t)]).reshape(n, n)
    h2 = (h2 * 0.95).tolist()
    H = lambda q: h2[int(q[1] / RES) + 1][int(q[0] / RES) + 1]
    key = lambda q: (int(q[0] / 0.5), int(q[1] / 0.5), int(mod2pi(q[2]) / math.radians(5)) % 72)
    prim = [(k / RMIN, d) for d in (1, -1) for k in (-1, -0.5, 0, 0.5, 1)]
    cnt = itertools.count()
    q = [(H(s), next(cnt), 0.0, s, 1, None, [s])]
    done, exp = set(), 0
    while q and exp < max_exp:
        f, _, g, u, dirn, par, seg = heapq.heappop(q)
        k = key(u) + (dirn,)
        if k in done:
            continue
        done.add(k)
        exp += 1
        node = (par, seg)
        if exp % 10 == 1:
            D = dubins(u, t, RMIN)
            if D and clr.free(D[1]):
                path = [D[1]]
                while node is not None:
                    path.append(node[1])
                    node = node[0]
                return [p for sg in path[::-1] for p in sg], exp
        for c, d in prim:
            sg = [arc(u, c, d * s_) for s_ in (0.25, 0.5, 0.75)]
            v = sg[-1]
            if not clr.free(sg) or H(v) == math.inf:
                continue
            ng = g + 0.75 * (1.0 if d > 0 else 2.0) + (1.0 if d != dirn else 0) + 0.05 * abs(c) * RMIN
            if key(v) + (d,) not in done:
                heapq.heappush(q, (ng + H(v), next(cnt), ng, v, d, node, sg))
    return None, exp


def m_hybrid(rng, run):
    N = 100
    won = ref = bad = 0
    lens, exps, limit = [], [], 0
    i = 0
    while i < N:
        n = int(SIZE / RES)
        g = np.zeros((n, n), bool)
        boxes = []
        for _ in range(7):
            w, h = rng.integers(4, 21, 2)                                       # 1 - 5 m
            r, c = rng.integers(0, n - 4, 2)
            r1, c1 = min(n, r + h), min(n, c + w)
            g[r:r1, c:c1] = True
            boxes.append((c * RES, r * RES, c1 * RES, r1 * RES))
        clr = Clearance(g)
        pose = lambda: (*rng.uniform(1.5, SIZE - 1.5, 2), rng.uniform(-math.pi, math.pi))
        s, t = pose(), pose()
        if math.hypot(s[0] - t[0], s[1] - t[1]) < 8 or not clr.free([s]) or not clr.free([t]):
            continue
        cs, ct = (tuple(int(v / RES) for v in (p[1], p[0])) for p in (s, t))
        if not np.isfinite(astar(clr.d[1:-1, 1:-1] < CAR[0][1] + RES, cs, ct)[0]):
            continue                                                            # not even a disc robot gets through
        D = dubins(s, t, RMIN)
        ref += bool(D and exact_free(boxes, D[1]))
        path, exp = hybrid_astar(clr, s, t)
        exps.append(exp)
        limit += path is None and exp >= 20000
        good = path is not None
        if good:                                                                 # independent re-check
            P = np.array(path)
            step = np.hypot(*np.diff(P[:, :2], axis=0).T)
            dth = np.abs((np.diff(P[:, 2]) + np.pi) % (2 * np.pi) - np.pi)
            curv = dth[step > 1e-6] / step[step > 1e-6]
            good = exact_free(boxes, path) and curv.max() < 1 / RMIN * 1.02 and step.max() < 0.3 \
                and np.hypot(P[-1, 0] - t[0], P[-1, 1] - t[1]) < 1e-2
            bad += not good
            lens.append(step.sum())
        won += good
        i += 1
        run.log(i, success=won / i, expansions=exp)
    v, r = won / N, ref / N
    return dict(ok=v > r and bad == 0, value=v, ref=r, metric="planning success",
                reason="success above the direct Dubins curve, all plans valid" if v > r and not bad else
                "success not above the direct Dubins curve, or invalid plans",
                notes=f"{N} problems, {bad} plans rejected by the re-check, {limit} stopped at 20000 expansions, "
                      f"{N - won - bad - limit} without a lattice plan, median {np.median(exps):.0f} expansions, "
                      f"mean length {np.mean(lens):.1f} m")


# ================================================================== D* Lite
class DStarLite:
    def __init__(self, g, s, t):
        self.g_map, self.s, self.last, self.t, self.km = g, s, s, t, 0.0
        self.g, self.rhs, self.q, self.key = {}, {t: 0.0}, [], {}
        self.exp = 0
        self.push(t)

    def calc(self, u):
        m = min(self.g.get(u, math.inf), self.rhs.get(u, math.inf))
        return round(m + octile(self.s, u) + self.km, 6), round(m, 6)            # equal keys must compare equal

    def push(self, u):
        self.key[u] = self.calc(u)
        heapq.heappush(self.q, (*self.key[u], u))

    def cost(self, a, b):
        d = (b[0] - a[0], b[1] - a[1])
        if self.g_map[a] or not step_ok(self.g_map, a, d):
            return math.inf
        return SQ2 if d[0] and d[1] else 1.0

    def nb(self, u):
        n, m = self.g_map.shape
        return [(u[0] + a, u[1] + b) for a, b in N8 if 0 <= u[0] + a < n and 0 <= u[1] + b < m]

    def update(self, u):
        if u != self.t:
            self.rhs[u] = min((self.cost(u, v) + self.g.get(v, math.inf) for v in self.nb(u)), default=math.inf)
        if self.g.get(u, math.inf) != self.rhs.get(u, math.inf):
            self.push(u)
        else:
            self.key.pop(u, None)

    def solve(self):
        while self.q:
            k1, k2, u = self.q[0]
            if self.key.get(u) != (k1, k2):                                      # stale entry
                heapq.heappop(self.q)
                continue
            ks = self.calc(self.s)
            if (k1, k2) >= ks and self.rhs.get(self.s, math.inf) == self.g.get(self.s, math.inf):
                break
            heapq.heappop(self.q)
            self.key.pop(u)
            kn = self.calc(u)
            if (k1, k2) < kn:
                self.push(u)
                continue
            self.exp += 1
            if self.g.get(u, math.inf) > self.rhs.get(u, math.inf):
                self.g[u] = self.rhs[u]
                for v in self.nb(u):
                    self.update(v)
            else:
                self.g[u] = math.inf
                for v in self.nb(u) + [u]:
                    self.update(v)
        return self.rhs.get(self.s, math.inf)

    def next(self):
        return min(self.nb(self.s), key=lambda v: self.cost(self.s, v) + self.g.get(v, math.inf))

    def changed(self, cells):
        self.km += octile(self.last, self.s)
        self.last = self.s
        todo = {(r + a, c + b) for r, c in cells for a in (-1, 0, 1) for b in (-1, 0, 1)}
        n, m = self.g_map.shape
        for u in todo:
            if 0 <= u[0] < n and 0 <= u[1] < m:
                self.update(u)


def m_dstar(rng, run):
    N = 100
    e_d = e_a = replans = wrong = reached = 0
    i = 0
    while i < N:
        true = rect_map(rng)
        s, t = free_cell(rng, true), free_cell(rng, true)
        if octile(s, t) < 25 or not np.isfinite(astar(true, s, t)[0]):
            continue
        known = np.zeros_like(true)
        rr, cc = np.indices(true.shape)

        def sense(p):
            new = true & ~known & (np.maximum(abs(rr - p[0]), abs(cc - p[1])) <= 5)
            known[new] = True
            return [tuple(map(int, x)) for x in np.argwhere(new)]

        sense(s)
        D = DStarLite(known, s, t)
        need = True
        for _ in range(2000):
            if need:
                c = D.solve()
                ca, _, na = astar(known, D.s, t)
                e_a += na
                replans += 1
                wrong += not (abs(c - ca) < 1e-6)
            if D.s == t:
                break
            D.s = D.next()
            if true[D.s]:
                wrong += 1
                break
            new = sense(D.s)
            need = bool(new)
            if new:
                D.changed(new)
        e_d += D.exp
        reached += D.s == t
        i += 1
        run.log(i, expansion_ratio=e_d / e_a, replans=replans)
    v = e_d / e_a
    ok = v < 1 and wrong == 0 and reached == N
    return dict(ok=ok, value=v, ref=1.0, metric="expansions / A* from scratch (lower is better)",
                reason="fewer expansions than A* from scratch at equal path cost" if ok else
                "not fewer expansions, or a path cost differs from A*",
                notes=f"{N} maps, {replans} replans, goal reached {reached}/{N}, {wrong} cost mismatches, "
                      f"{e_d} vs {e_a} expansions")


# ================================================================== Theta*
def los(g, a, b):
    """Line of sight between cell centres: every cell touched by the segment is free (supercover)."""
    (r, c), (r1, c1) = a, b
    dr, dc = abs(r1 - r), abs(c1 - c)
    sr, sc = (1 if r1 > r else -1), (1 if c1 > c else -1)
    e = dr - dc
    dr2, dc2 = 2 * dr, 2 * dc
    for _ in range(dr + dc + 1):
        if g[r, c]:
            return False
        if (r, c) == (r1, c1):
            return True
        if e > 0:
            r += sr
            e -= dc2
        elif e < 0:
            c += sc
            e += dr2
        else:                                                                    # through a corner: both sides free
            if g[r + sr, c] or g[r, c + sc]:
                return False
            r += sr
            c += sc
            e += dr2 - dc2
    return (r, c) == (r1, c1)


def theta_star(g, s, t):
    q, G, par, done = [(math.dist(s, t), s)], {s: 0.0}, {s: s}, set()
    while q:
        _, u = heapq.heappop(q)
        if u in done:
            continue
        done.add(u)
        if u == t:
            p = [u]
            while par[p[-1]] != p[-1]:
                p.append(par[p[-1]])
            return G[t], p[::-1]
        for d in N8:
            if not step_ok(g, u, d):
                continue
            v = (u[0] + d[0], u[1] + d[1])
            if v in done:
                continue
            w = par[u] if los(g, par[u], v) else u
            c = G[w] + math.dist(w, v)
            if c < G.get(v, math.inf) - 1e-12:
                G[v], par[v] = c, w
                heapq.heappush(q, (c + math.dist(v, t), v))
    return math.inf, []


def m_theta(rng, run):
    N = 200
    ratio, miss, bad, i = [], 0, 0, 0
    while i < N:
        g = rect_map(rng)
        s, t = free_cell(rng, g), free_cell(rng, g)
        ca = astar(g, s, t)[0]
        if octile(s, t) < 15 or not np.isfinite(ca):
            continue
        c, p = theta_star(g, s, t)
        i += 1
        if not p:
            miss += 1
            continue
        for a, b in zip(p, p[1:]):                                               # independent check: dense sampling
            q = np.linspace(a, b, int(math.dist(a, b) * 20) + 2)
            f = q + 0.5 - 1e-9
            bad += bool(g[np.floor(f[:, 0]).astype(int), np.floor(f[:, 1]).astype(int)].any())
        ratio.append(c / ca)
        run.log(i, ratio=ratio[-1])
    v = float(np.mean(ratio)) if ratio else math.inf
    ok = v < 1 and not miss and not bad
    return dict(ok=ok, value=v, ref=1.0, metric="path length / grid A* (lower is better)",
                reason="shorter than grid A*, all solved, all segments free" if ok else
                "not shorter than grid A*, unsolved maps, or a blocked segment",
                notes=f"{N} maps, {miss} unsolved, {bad} blocked segments, best ratio {min(ratio):.3f}, worst "
                      f"{max(ratio):.3f}")


# ================================================================== OMPL
def m_ompl(rng, run):
    import ompl
    from ompl import base as ob
    from ompl import geometric as og
    from ompl import util as ou
    ou.setLogLevel(ou.LOG_ERROR)
    ou.RNG.setSeed(int(rng.integers(1, 2 ** 31 - 1)))
    nj, L = 6, 0.5

    def points(q):
        a = np.cumsum(q)
        j = np.concatenate([[[0, 0]], np.cumsum(L * np.stack([np.cos(a), np.sin(a)], 1), 0)])
        f = np.linspace(0, 1, 6)[None, :, None]
        return (j[:-1, None] * (1 - f) + j[1:, None] * f).reshape(-1, 2)

    def free(q, obs, margin=0.0):
        P = points(np.asarray(q))
        d = np.linalg.norm(P[:, None] - obs[None, :, :2], axis=2) - obs[None, :, 2]
        return bool((d > margin).all())

    N, won, ref, bad, i, ts, nc = 100, 0, 0, 0, 0, [], 0
    import time
    while i < N:
        rad, ang = rng.uniform(1.0, 2.6, 5), rng.uniform(-np.pi, np.pi, 5)
        obs = np.c_[rad * np.cos(ang), rad * np.sin(ang), rng.uniform(0.2, 0.4, 5)]
        qs, qt = rng.uniform(-2.6, 2.6, (2, nj)) * np.array([1.0, .6, .6, .6, .6, .6])
        if not free(qs, obs, 0.05) or not free(qt, obs, 0.05) or np.abs(qs - qt).max() < 1.0:
            continue
        i += 1
        ref += all(free(q, obs) for q in np.linspace(qs, qt, 200))
        sp = ob.RealVectorStateSpace(nj)
        b = ob.RealVectorBounds(nj)
        b.setLow(-np.pi)
        b.setHigh(np.pi)
        sp.setBounds(b)
        ss = og.SimpleSetup(sp)
        ss.setStateValidityChecker(lambda st: free([st[k] for k in range(nj)], obs, 0.02))
        ss.getSpaceInformation().setStateValidityCheckingResolution(0.005)
        a, z = sp.allocState(), sp.allocState()
        for k in range(nj):
            a[k], z[k] = float(qs[k]), float(qt[k])
        ss.setStartAndGoalStates(a, z)
        ss.setPlanner(og.RRTConnect(ss.getSpaceInformation()))
        t0 = time.time()
        ss.solve(5.0)
        ts.append(time.time() - t0)
        if ss.haveExactSolutionPath():
            pa = ss.getSolutionPath()
            W = np.array([[st[k] for k in range(nj)] for st in pa.getStates()])
            dense = np.concatenate([np.linspace(p, q, 100) for p, q in zip(W, W[1:])])
            good = all(free(q, obs) for q in dense) and np.allclose(W[0], qs) and np.allclose(W[-1], qt, atol=1e-6)
            bad += not good
            won += good
            nc += len(W)
        run.log(i, success=won / i, seconds=ts[-1])
    v, r = won / N, ref / N
    ok = v > r and not bad
    return dict(ok=ok, value=v, ref=r, metric="planning success",
                reason="success above the straight joint-space line, all plans valid" if ok else
                "success not above the straight line, or invalid plans",
                notes=f"ompl {getattr(ompl, '__version__', '?')}, {N} problems, {bad} plans rejected by the re-check, "
                      f"median planning time {np.median(ts):.3f} s, {nc / max(won, 1):.1f} waypoints per plan")


# ================================================================== CBS
N5 = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]


def st_astar(g, h, s, t, vc, ec, tmax):
    last = max([k[1] for k in vc if k[0] == t], default=-1)
    q, seen, cnt = [(h[s], 0, 0, s, None)], set(), itertools.count(1)
    while q:
        f, _, k, u, par = heapq.heappop(q)
        if (u, k) in seen:
            continue
        seen.add((u, k))
        if u == t and k > last:
            p = [u]
            while par is not None:
                p.append(par[0])
                par = par[1]
            return p[::-1]
        if k >= tmax:
            continue
        for d in N5:
            v = (u[0] + d[0], u[1] + d[1])
            if not (0 <= v[0] < g.shape[0] and 0 <= v[1] < g.shape[1]) or g[v] or (v, k + 1) in vc \
                    or (u, v, k + 1) in ec or (v, k + 1) in seen:
                continue
            heapq.heappush(q, (k + 1 + h[v], next(cnt), k + 1, v, (u, par)))
    return None


def conflict(P):
    at = lambda p, k: p[min(k, len(p) - 1)]
    for k in range(max(map(len, P))):
        seen = {}
        for i, p in enumerate(P):
            u = at(p, k)
            if u in seen:
                return ("v", seen[u], i, u, k)
            seen[u] = i
        if k:
            mv = {(at(p, k - 1), at(p, k)): i for i, p in enumerate(P) if at(p, k - 1) != at(p, k)}
            for (a, b), i in mv.items():
                j = mv.get((b, a))
                if j is not None and i < j:
                    return ("e", i, j, (a, b), k)
    return None


def bfs(g, t):
    from collections import deque
    h, q = {t: 0}, deque([t])
    while q:
        u = q.popleft()
        for d in N5[1:]:
            v = (u[0] + d[0], u[1] + d[1])
            if 0 <= v[0] < g.shape[0] and 0 <= v[1] < g.shape[1] and not g[v] and v not in h:
                h[v] = h[u] + 1
                q.append(v)
    return h


def m_cbs(rng, run):
    N, A, n = 100, 8, 12
    won = ref = bad = i = 0
    nodes, over = [], []
    while i < N:
        g = rng.random((n, n)) < 0.15
        fr = [tuple(map(int, c)) for c in np.argwhere(~g)]
        H0 = bfs(g, fr[0])
        comp = [c for c in fr if c in H0]
        if len(comp) < 0.7 * len(fr):
            continue
        S = [comp[k] for k in rng.permutation(len(comp))[:A]]
        T = [comp[k] for k in rng.permutation(len(comp))[:A]]
        H = [bfs(g, t) for t in T]
        i += 1
        root = [st_astar(g, H[a], S[a], T[a], set(), set(), 100) for a in range(A)]
        lb = sum(len(p) - 1 for p in root)
        ref += conflict(root) is None
        cnt = itertools.count()
        q = [(lb, next(cnt), root, [set() for _ in range(A)], [set() for _ in range(A)])]
        sol, k = None, 0
        while q and k < 5000:
            c, _, P, V, E = heapq.heappop(q)
            k += 1
            cf = conflict(P)
            if cf is None:
                sol = (c, P)
                break
            kind, a1, a2, w, t = cf
            for a in (a1, a2):
                V2, E2 = list(V), list(E)
                if kind == "v":
                    V2[a] = V[a] | {(w, t)}
                else:
                    E2[a] = E[a] | {(w if a == a1 else w[::-1]) + (t,)}
                p = st_astar(g, H[a], S[a], T[a], V2[a], E2[a], 100)
                if p:
                    P2 = list(P)
                    P2[a] = p
                    heapq.heappush(q, (sum(len(x) - 1 for x in P2), next(cnt), P2, V2, E2))
        nodes.append(k)
        if sol:
            T_ = max(map(len, sol[1]))                                           # independent re-check
            X = np.array([p + [p[-1]] * (T_ - len(p)) for p in sol[1]])
            good = all(len({tuple(x) for x in X[:, j]}) == A for j in range(T_)) and not any(
                (X[a, j] == X[b, j + 1]).all() and (X[b, j] == X[a, j + 1]).all()
                for j in range(T_ - 1) for a in range(A) for b in range(a)) \
                and (np.abs(np.diff(X, axis=1)).sum(2) <= 1).all() and not g[X[..., 0], X[..., 1]].any()
            bad += not good
            won += good
            over.append(sol[0] / max(lb, 1))
        run.log(i, solved=won / i, tree_nodes=k)
    v, r = won / N, ref / N
    ok = v > r and not bad
    return dict(ok=ok, value=v, ref=r, metric="conflict-free solution rate",
                reason="above uncoordinated shortest paths, all plans valid" if ok else
                "not above uncoordinated shortest paths, or invalid plans",
                notes=f"{N} problems, {A} agents, {bad} plans rejected by the re-check, median {np.median(nodes):.0f} "
                      f"tree nodes, {sum(k >= 5000 for k in nodes)} node-limit stops, sum of costs / lower bound "
                      f"{np.mean(over):.3f}")


# ================================================================== ORCA (RVO2 linear programs)
EPS = 1e-5


def det(a, b):
    return a[0] * b[1] - a[1] * b[0]


def lp1(L, k, R, opt, dirn, res):
    p, d = L[k]
    dp = p[0] * d[0] + p[1] * d[1]
    disc = dp * dp + R * R - (p[0] ** 2 + p[1] ** 2)
    if disc < 0:
        return False, res
    s = math.sqrt(disc)
    tl, tr = -dp - s, -dp + s
    for pi, di in L[:k]:
        den, num = det(d, di), det(di, (p[0] - pi[0], p[1] - pi[1]))
        if abs(den) <= EPS:
            if num < 0:
                return False, res
            continue
        t = num / den
        if den >= 0:
            tr = min(tr, t)
        else:
            tl = max(tl, t)
        if tl > tr:
            return False, res
    if dirn:
        t = tr if opt[0] * d[0] + opt[1] * d[1] > 0 else tl
    else:
        t = min(max(d[0] * (opt[0] - p[0]) + d[1] * (opt[1] - p[1]), tl), tr)
    return True, (p[0] + t * d[0], p[1] + t * d[1])


def lp2(L, R, opt, dirn):
    n = math.hypot(*opt)
    res = (opt[0] * R, opt[1] * R) if dirn else ((opt[0] / n * R, opt[1] / n * R) if n > R else opt)
    for i, (p, d) in enumerate(L):
        if det(d, (p[0] - res[0], p[1] - res[1])) > 0:
            ok, r = lp1(L, i, R, opt, dirn, res)
            if not ok:
                return i, res
            res = r
    return len(L), res


def lp3(L, start, R, res):
    dist = 0.0
    for i in range(start, len(L)):
        p, d = L[i]
        if det(d, (p[0] - res[0], p[1] - res[1])) > dist:
            P = []
            for pj, dj in L[:i]:
                de = det(d, dj)
                if abs(de) <= EPS:
                    if d[0] * dj[0] + d[1] * dj[1] > 0:
                        continue
                    pt = ((p[0] + pj[0]) / 2, (p[1] + pj[1]) / 2)
                else:
                    t = det(dj, (p[0] - pj[0], p[1] - pj[1])) / de
                    pt = (p[0] + t * d[0], p[1] + t * d[1])
                dd = (dj[0] - d[0], dj[1] - d[1])
                m = math.hypot(*dd)
                P.append((pt, (dd[0] / m, dd[1] / m)))
            k, r = lp2(P, R, (-d[1], d[0]), True)
            if k == len(P):
                res = r
            dist = det(d, (p[0] - res[0], p[1] - res[1]))
    return res


def orca_step(X, V, Vp, r, vmax, tau, dt):
    out = np.empty_like(V)
    for i in range(len(X)):
        L = []
        order = np.argsort(np.linalg.norm(X - X[i], axis=1))[1:11]
        for j in order:
            rp, rv = X[j] - X[i], V[i] - V[j]
            d2, R = rp @ rp, 2 * r
            if d2 > R * R:
                w = rv - rp / tau
                wl2, dp = w @ w, w @ rp
                if dp < 0 and dp * dp > R * R * wl2:
                    wl = math.sqrt(wl2)
                    uw = w / wl
                    d, u = (uw[1], -uw[0]), (R / tau - wl) * uw
                else:
                    leg = math.sqrt(d2 - R * R)
                    if det(rp, w) > 0:
                        d = ((rp[0] * leg - rp[1] * R) / d2, (rp[0] * R + rp[1] * leg) / d2)
                    else:
                        d = (-(rp[0] * leg + rp[1] * R) / d2, -(-rp[0] * R + rp[1] * leg) / d2)
                    u = (rv @ np.array(d)) * np.array(d) - rv
            else:
                w = rv - rp / dt
                wl = math.sqrt(w @ w) + 1e-12
                uw = w / wl
                d, u = (uw[1], -uw[0]), (R / dt - wl) * uw
            L.append((tuple(V[i] + 0.5 * u), tuple(d)))
        k, res = lp2(L, vmax, tuple(Vp[i]), False)
        out[i] = lp3(L, k, vmax, res) if k < len(L) else res
    return out


def m_orca(rng, run):
    scenes, n, r, dt, vmax = 40, 16, 0.3, 0.1, 1.2
    score = {"orca": 0, "straight": 0}
    arr, mind, times = [], [], []
    for sc in range(scenes):
        a = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(-0.08, 0.08, n)
        X0 = 6 * np.c_[np.cos(a), np.sin(a)] + rng.uniform(-0.2, 0.2, (n, 2))
        G = -X0
        for how in score:
            X, V, md = X0.copy(), np.zeros((n, 2)), np.inf
            for k in range(600):
                D = G - X
                dist = np.linalg.norm(D, axis=1, keepdims=True)
                Vp = D / np.maximum(dist, 1e-9) * np.minimum(1.0, dist / dt)
                Vp = Vp + rng.normal(0, 1e-3, Vp.shape)                         # breaks exact symmetry
                V = orca_step(X, V, Vp, r + 0.01, vmax, 4.0, dt) if how == "orca" else Vp
                X = X + V * dt
                md = min(md, float(np.min(np.linalg.norm(X[:, None] - X[None], axis=2) + 1e9 * np.eye(n))))
                if (np.linalg.norm(G - X, axis=1) < 0.15).all():
                    break
            there = np.linalg.norm(G - X, axis=1) < 0.15
            score[how] += bool(there.all() and md >= 2 * r)
            if how == "orca":
                arr.append(there.mean())
                mind.append(md)
                times.append((k + 1) * dt)
        run.log(sc, success=score["orca"] / (sc + 1), min_distance=mind[-1])
    v, ref = score["orca"] / scenes, score["straight"] / scenes
    return dict(ok=v > ref, value=v, ref=ref, metric="collision-free arrival rate (scenes)",
                reason="above straight preferred velocities" if v > ref else "not above straight preferred velocities",
                notes=f"{scenes} scenes, {n} agents, agents arrived {np.mean(arr):.3f}, smallest centre distance "
                      f"{min(mind):.3f} m (contact 0.6 m), mean finish {np.mean(times):.1f} s")


if __name__ == "__main__":
    run_model({"hybrid_astar": m_hybrid, "dstar_lite": m_dstar, "theta_star": m_theta, "ompl": m_ompl, "cbs": m_cbs,
               "orca": m_orca}, NOTES, "nbp", "NAV_N")
