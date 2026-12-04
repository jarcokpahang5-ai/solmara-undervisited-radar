#!/usr/bin/env python3
"""Undervisited Radar: rank the eligible games likeliest to break out.

Model (fitted offline on the 12 public practice snapshots):
  * Per game, features describe its recent daily-visits trajectory
    (levels, log-linear slopes, acceleration, consistency), its staying
    power (favorites share, session length), its headroom to 100k, and
    its standing inside this snapshot (percentile features).
  * A ridge regression on those features predicts log(1 + visits gained
    over the next 30 days).  A game is scored by its margin: predicted
    log gain minus log(visits still needed to reach 100,000).
  * The margin is turned into a breakout probability with the empirical
    distribution of the regression residuals from the practice data.
  * Platform drift, measured on established games (>= 25k visits),
    reveals the kind of week: dead weeks (drift < 0.93) get an empty
    list; otherwise the pick count maximises the expected contest
    score for the estimated number of breakouts, with floors by week
    kind (quiet >= 3, normal >= 5, viral = 10).
"""

import bisect
import json
import math
import os

# Ridge weights over [bias] + 22 base features + 11 interactions,
# fitted on the practice snapshots (standardisation folded in).
WEIGHTS = [
    2.141635, 0.937943, -0.375195, 0.522684, -2.02306, -0.490744,
    -0.455389, 0.118136, -2.747433, 0.585168, -0.003194, -0.010118,
    -0.000276, 0.602815, 0.027142, -0.045631, 0.043967, 0.475606,
    -0.349221, 0.059335, 0.306771, 0.845475, -0.2734, 1.388529,
    0.221643, -0.20029, 0.271862, 0.058517, 0.022164, -0.324455,
    -0.479427, -0.147056, 3.839736, -0.779057,
]

# Residual quantiles of the fitted regression (100 points, q=0.005..0.995).
RESID_Q = [
    -1.3739, -1.1422, -1.0018, -0.9091, -0.8462, -0.8002, -0.7566,
    -0.7148, -0.6711, -0.6411, -0.6125, -0.5906, -0.5731, -0.5485,
    -0.529, -0.5112, -0.4923, -0.4741, -0.4558, -0.4379, -0.423,
    -0.408, -0.3897, -0.3802, -0.3654, -0.3533, -0.3411, -0.3278,
    -0.3185, -0.3046, -0.2944, -0.2839, -0.2754, -0.2665, -0.2538,
    -0.2403, -0.2251, -0.211, -0.197, -0.1875, -0.1754, -0.1643,
    -0.1544, -0.1403, -0.1279, -0.1169, -0.1033, -0.0948, -0.0854,
    -0.0743, -0.0571, -0.0493, -0.0368, -0.0188, -0.0079, 0.0025,
    0.0148, 0.0338, 0.0493, 0.062, 0.0727, 0.0832, 0.0963, 0.1107,
    0.1265, 0.14, 0.1538, 0.1651, 0.1858, 0.1996, 0.2114, 0.2261,
    0.2358, 0.2525, 0.2675, 0.2806, 0.296, 0.3183, 0.3326, 0.3526,
    0.3754, 0.405, 0.4346, 0.4565, 0.4814, 0.5135, 0.5496, 0.5843,
    0.6193, 0.6535, 0.7059, 0.759, 0.8181, 0.8882, 0.9685, 1.0426,
    1.1566, 1.3304, 1.7456, 2.7465,
]

DISCOUNT = [1.0 / math.log2(i + 2) for i in range(10)]
CUM_DISCOUNT = []
_acc = 0.0
for _v in DISCOUNT:
    _acc += _v
    CUM_DISCOUNT.append(_acc)


def _slope_of(vals, fallback):
    if len(vals) < 3:
        return fallback
    n = len(vals)
    mx = (n - 1) / 2.0
    my = sum(vals) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den <= 0:
        return fallback
    return sum((i - mx) * (v - my) for i, v in enumerate(vals)) / den


def _base_feats(g):
    dv = [float(x) for x in g.get("daily_visits", [])]
    n = len(dv)
    start = 0
    while start < n and dv[start] == 0:
        start += 1
    s = dv[start:]
    ys = [math.log(max(x, 1.0)) for x in s] if s else [0.0]
    m = len(ys)
    mx = (m - 1) / 2.0
    my = sum(ys) / m
    den = sum((i - mx) ** 2 for i in range(m))
    slope = sum((i - mx) * (v - my) for i, v in enumerate(ys)) / den if den > 0 else 0.0
    if den > 0:
        resid = [v - (my + slope * (i - mx)) for i, v in enumerate(ys)]
        rsd = math.sqrt(sum(r * r for r in resid) / m)
    else:
        rsd = 0.0
    slope7 = _slope_of(ys[-7:], slope)
    slope_first = _slope_of(ys[:7], slope)
    last3 = sum(dv[-3:]) / 3.0 if n else 0.0
    last7 = sum(dv[-7:]) / min(7, n) if n else 0.0
    prev7 = sum(dv[-14:-7]) / 7.0 if n >= 14 else 0.0
    visits = g.get("visits", 0)
    fav = (g.get("favorites", 0) / visits) if visits else 0.0
    ups = 0.0
    if len(s) > 1:
        ups = sum(1 for i in range(1, len(s)) if s[i] > s[i - 1]) / (len(s) - 1)
    return {
        "log_last3": math.log1p(last3),
        "log_last7": math.log1p(last7),
        "log_lastday": math.log1p(dv[-1]) if n else 0.0,
        "slope": slope,
        "slope7": slope7,
        "accel": slope7 - slope_first,
        "growth": math.log(last7 / prev7) if (prev7 > 0 and last7 > 0)
                  else (2.0 if last7 > 0 else 0.0),
        "rsd": rsd,
        "fav": fav,
        "sess": float(g.get("avg_session_min", 0.0)),
        "log_visits": math.log1p(visits),
        "log_need": math.log(max(100000 - visits, 1)),
        "days": float(g.get("days_since_release", 0)),
        "new": 1.0 if g.get("days_since_release", 0) <= 14 else 0.0,
        "spike": (max(dv) / last3) if (dv and last3 > 0) else 0.0,
        "ups": ups,
        "nz": float(len(s)),
    }


def _drift(games, established_only):
    pool = [g for g in games if g.get("visits", 0) >= 25000] if established_only else list(games)
    if not pool:
        pool = list(games)
    a = sum(sum(g.get("daily_visits", [])[:3]) for g in pool)
    b = sum(sum(g.get("daily_visits", [])[-3:]) for g in pool)
    return b / a if a else 1.0


def _xvec(f):
    x = [
        f["log_last3"], f["log_last7"], f["log_lastday"], f["slope"],
        f["slope7"], f["accel"], f["growth"], f["rsd"], f["fav"],
        f["sess"], f["log_visits"], f["days"], f["new"], f["spike"],
        f["ups"], f["nz"], f["p_slope"], f["p_last3"], f["p_fav"],
        f["p_sess"], f["de"], f["da"],
        f["slope"] * f["fav"] * 10.0,
        f["slope"] * f["sess"] / 10.0,
        f["slope7"] * f["fav"] * 10.0,
        f["log_last3"] * f["slope"],
        f["fav"] * 10.0,
        f["sess"] * f["slope"],
        f["accel"] * f["log_last3"],
        f["new"] * f["slope"] * 3.0,
        f["new"] * f["log_last3"],
        f["slope"] * f["de"],
        f["ups"] * f["slope"] * 3.0,
    ]
    return x


def _prob(margin):
    # P(residual >= -margin) from the empirical residual quantiles.
    idx = bisect.bisect_left(RESID_Q, -margin)
    q = 0.005 + 0.01 * idx
    p = 1.0 - q
    return min(max(p, 0.001), 0.999)


def rank_games(games):
    if not games:
        return []
    de = _drift(games, True)
    da = _drift(games, False)
    elig = [g for g in games if g.get("visits", 0) < 25000]
    if not elig:
        return []
    bfs = [_base_feats(g) for g in elig]

    def pct(key, val):
        return sum(1 for b in bfs if b[key] < val) / len(bfs)

    scored = []
    for g, f in zip(elig, bfs):
        f["p_slope"] = pct("slope", f["slope"])
        f["p_last3"] = pct("log_last3", f["log_last3"])
        f["p_fav"] = pct("fav", f["fav"])
        f["p_sess"] = pct("sess", f["sess"])
        f["de"] = de
        f["da"] = da
        x = _xvec(f)
        pred = WEIGHTS[0] + sum(w * v for w, v in zip(WEIGHTS[1:], x))
        scored.append((pred - f["log_need"], g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    probs = [_prob(margin) for margin, _ in scored]

    if de < 0.93:
        return []
    b_hat = sum(probs) * 2.0
    best_k, best_e = 0, -1.0
    for k in range(1, min(10, len(scored)) + 1):
        num = sum(probs[i] * DISCOUNT[i] for i in range(k))
        den_n = max(k, min(int(round(b_hat)), 10))
        e = num / CUM_DISCOUNT[den_n - 1]
        if e > best_e:
            best_e, best_k = e, k
    k = best_k
    if de >= 1.20:
        k = max(k, 10)
    elif de >= 1.04:
        k = max(k, 5)
    else:
        k = max(k, 3)
    k = min(k, 10, len(scored))
    return [gid for _, gid in scored[:k]]


def solve_snapshot(snap):
    games = snap.get("games", []) if isinstance(snap, dict) else []
    return rank_games(games)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        ranked = []
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                snap = json.load(fh)
            ranked = solve_snapshot(snap)
        except Exception:
            ranked = []
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")


if __name__ == "__main__":
    main()
