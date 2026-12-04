#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot {"snapshot_date": ..., "games": [...]} from /input/<id>.in
(or $MAKEFUN_INPUT_DIR / an argv path) and writes {"ranked": [...]} to
/output/<id>.out (or $MAKEFUN_OUTPUT_DIR).  Pure standard library.

Approach: two logistic models (one for established games, one for fresh
launches, plus one pooled model) score every eligible game (visits < 25,000)
on how likely it is to reach 100,000 visits within 30 days, and that score
is averaged 50/50 with a second model: a ridge regression on log final
visits, turned into P(final visits >= 100,000) under a normal residual
model.  The regression sees the same features plus a projected 30-day total
(trend-extrapolated from the last-3-day level and the growth slope), the
daily multiple the game still needs, and fresh-launch shape (slope over its
nonzero days only, growth since its first nonzero day, days since launch).
The blend matters because the binary label throws away how close a game
came: the regression lifts near-the-line games the classifier underrates,
which is what the quiet weeks turn on.  Features capture sustained growth
(log-slopes over 7/14 days, fit quality, acceleration), spike-vs-sustain
shape (max/median, last/max, days since the peak), staying power (favorites
share, session length), recency, and the whole platform's drift that week.
The week's drift and median growth also decide the no-breakout case: a weak,
shrinking week yields an empty list.  The list length adapts to how many
games clear a probability floor of 0.15, since a short list scores far better
on quiet weeks with only a couple of breakouts.
"""
import json
import math
import os
import sys

# --- fitted weights: logistic regression on the 12 public practice
# snapshots (2325 eligible games, 57 breakouts).  Each model standardises
# features with its own mu/sd.  "all" is pooled; "est"/"new" split games by
# whether they have more than 5 nonzero days.  The entry averages the pooled
# probability with the matching split model's probability.
KEYS = [
    "logL3", "logL7", "relL3", "r14", "r7", "r14sq", "r14pos", "r14neg",
    "fit14", "fit7", "spike", "last_over_max", "last3_over_max", "fav",
    "sess", "logdays", "nz", "drift", "drift_x_r", "drift_x_L", "logneed",
    "ratio", "l3_over_f3", "newlaunch", "fav_x_new", "sess_x_new",
    "logL3_x_new", "logdays_x_new", "frac_up", "days_since_max",
    "max_recent", "logL3_x_r", "fav_x_r", "sess_x_r", "accel", "momentum",
    "logfav", "lifetime_avg", "l3_over_lifetime", "sess_x_fav",
]
MODELS = {
    "all": {
        "mu": [4.71223, 4.62482, -0.0986617, 0.0149449, 0.014251, 0.00761276, 0.0138879, -0.022591, 0.384771, 0.360297, 60.8097, 0.677333, 0.640609, 0.0524672, 13.8987, 3.57277, 11.9316, 0.00803581, 0.000544726, 0.0374712, 11.447, 47.6108, 109.732, 0.143656, 0.00753034, 1.92133, 0.802101, 0.136979, 0.372535, 5.4628, 0.391398, 0.0974144, 0.00083787, 0.0114678, -0.000693961, 1.36939, 4.96895, 4.52726, 1.69879, 0.0867821],
        "sd": [1.54611, 1.50224, 1.5481, 0.0859617, 0.141974, 0.0148024, 0.0375885, 0.0411278, 0.33523, 0.317374, 269.147, 0.269529, 0.217632, 0.029847, 7.74814, 1.58174, 4.02776, 0.0186426, 0.0020165, 0.0931111, 0.0714767, 170.967, 315.144, 0.35074, 0.021821, 5.51369, 2.00449, 0.385104, 0.162606, 4.71219, 0.488063, 0.503947, 0.00513706, 0.066855, 0.107341, 1.19229, 1.41451, 1.59876, 1.99335, 0.08429],
        "intercept": -5.20821,
        "weights": [0.311374, 0.281568, 0.238189, 0.0440269, -0.167587, -0.0153538, 0.141036, 0.0189718, 0.15323, 0.0858136, 0.0609967, 0.334191, 0.255412, 0.216418, 0.143382, -0.162498, 0.0357524, 0.178918, 0.0387279, 0.263327, 0.0502335, -0.119312, -0.183922, 0.0830193, 0.0609037, 0.212988, 0.118482, -0.241509, 0.292728, -0.107501, 0.0530741, 0.193237, 0.0282988, 0.112926, -0.256915, 0.233206, 0.31214, 0.295749, -0.0879832, 0.000973564],
    },
    "est": {
        "mu": [4.56607, 4.58294, -0.244187, 0.0184124, 0.0176021, 0.0068812, 0.013702, -0.0201671, 0.401486, 0.372905, 3.04007, 0.647329, 0.6327, 0.0524753, 13.9866, 4.01217, 13.4465, 0.00830084, 0.00061103, 0.0377731, 11.4389, 14.3358, 49.2948, 0, 0, 0, 0, 0, 0.389467, 6.19839, 0.312908, 0.121098, 0.000973294, 0.013588, -0.000810377, 1.08144, 5.17505, 4.30432, 1.84771, 0.0871727],
        "sd": [1.55861, 1.54533, 1.56085, 0.0808838, 0.146481, 0.0125684, 0.035422, 0.0345013, 0.330321, 0.310391, 5.2528, 0.271965, 0.220389, 0.0296477, 7.7619, 1.23899, 1.64719, 0.0187232, 0.00193266, 0.0912526, 0.0736844, 108.032, 213.057, 1e-09, 1e-09, 1e-09, 1e-09, 1e-09, 0.163933, 4.68316, 0.463677, 0.4714, 0.00481376, 0.0645963, 0.115996, 0.700915, 1.32431, 1.56874, 2.11542, 0.0837065],
        "intercept": -5.67204,
        "weights": [0.301726, 0.277158, 0.282074, 0.0997052, -0.0787104, 0.0268832, 0.196771, 0.0768191, 0.0384439, 0.0569243, -0.420188, 0.377036, 0.348893, 0.181069, 0.102062, -0.123039, 0.178033, 0.11202, 0.000890543, 0.22837, -0.0204844, -0.112685, -0.0718936, 0, 0, 0, 0, 0, 0.258871, -0.0319849, -0.0220387, 0.255806, 0.196196, 0.116344, -0.168921, 0.0514524, 0.334534, 0.24414, -0.0522911, -0.0141788],
    },
    "new": {
        "mu": [5.58348, 4.87447, 0.768824, -0.00572512, -0.00572512, 0.0119736, 0.014996, -0.0370401, 0.285135, 0.285135, 405.179, 0.856192, 0.68776, 0.0524193, 13.3746, 0.953523, 2.9012, 0.00645596, 0.000149482, 0.0356711, 11.4953, 245.966, 470.002, 1, 0.0524193, 13.3746, 5.58348, 0.953523, 0.2716, 1.07784, 0.859281, -0.0437634, 3.05978e-05, -0.00117061, 0, 3.08591, 3.74038, 5.85622, 0.81103, 0.0844541],
        "sd": [1.12814, 1.18366, 1.1321, 0.109274, 0.109274, 0.0236937, 0.0485218, 0.0665969, 0.346789, 0.346789, 604.66, 0.165599, 0.19382, 0.0310084, 7.64464, 0.503753, 1.23538, 0.0180746, 0.00242021, 0.103482, 0.0216628, 296.57, 518.832, 1e-09, 0.0310084, 7.64464, 1.12814, 0.503753, 0.109362, 1.17353, 0.347731, 0.648014, 0.00669368, 0.0778009, 1e-09, 1.87781, 1.30798, 1.0297, 0.251457, 0.0876515],
        "intercept": -4.17495,
        "weights": [0.338391, 0.30088, -0.0595208, 0.0615109, 0.0615109, -0.0853609, -0.13094, -0.120966, 0.305715, 0.305715, -0.184825, -0.341853, -0.535434, 0.134009, 0.253239, -0.210863, -0.00168647, 0.461277, 0.161465, 0.295748, 0.202989, -0.190407, -0.17676, 0, 0.134009, 0.253239, 0.338391, -0.210863, 0.498303, -0.286508, 0.42062, 0.17677, -0.353641, 0.340434, 0, 0.471062, 0.417242, 0.452806, 0.0475994, 0.00372058],
    },
}
# --- ridge model: predicts log(final visits) from the same 40 features
# plus 6 extra ones (see RIDGE_KEYS).  Fitted by ridge regression (lambda
# 30) on the 12 public practice snapshots (2325 eligible games), target
# log(final visits at the end of the 30 days).  Turned into a breakout
# probability with a normal residual model: Phi((pred - log 100000)/sigma).
RIDGE_KEYS = KEYS + [
    "proj30", "need_mult", "nz_slope", "launch_growth", "last_over_l3",
    "nz_age",
]
RIDGE_YM = 9.049550184178516
RIDGE_SIGMA = 0.4710781541712331
RIDGE_MU = [4.712228743890272, 4.624822707388195, -0.0986617380399736, 0.014944928995248213, 0.014250967803909925, 0.00761275890543263, 0.013887911865089366, -0.022590987085238993, 0.38477130372307183, 0.35986650081263355, 60.8096894820923, 0.6773331513959756, 0.6406094978947476, 0.052467210006016916, 13.898709677419369, 3.5727746340272803, 11.931612903225806, 0.00803580886738354, 0.0005447257894106328, 0.03747116003843399, 11.446982157075968, 47.610795339180406, 109.73187600929094, 0.14365591397849461, 0.007530336388102456, 1.9213333333333336, 0.8021005036311073, 0.13697925545307582, 0.3725345622119865, 5.462795698924731, 0.3913978494623656, 0.09741444220122675, 0.0008378698724612691, 0.011467846605853272, -0.0006939611913383295, 1.369390730892297, 4.968954805203439, 4.52725614158717, 1.6987863021839733, 0.08678214957649823, -1.9466237347668858, 3.3640129388109345, 0.01494492899524822, 0.16690979961260458, 1.0713033853551879, 10.931612903225806]
RIDGE_SD = [1.5461124279882394, 1.5022400151672886, 1.5481036512848372, 0.08596166589102133, 0.1419741423159666, 0.014802351709870338, 0.03758852734132577, 0.041127827061654694, 0.33523025413368884, 0.31718438978177116, 269.147344907234, 0.26952860714124977, 0.21763157057743895, 0.029846974926636672, 7.748135707201991, 1.5817431155028097, 4.0277599340967605, 0.018642624994410016, 0.0020164958485366425, 0.09311114037343676, 0.07147674885333805, 170.96660519880984, 315.14445600765987, 0.35074049147124814, 0.021821008098649133, 5.513689780574885, 2.004489813927325, 0.3851035665407574, 0.16260607065088292, 4.712191090378182, 0.4880630829089621, 0.5039474024654624, 0.005137057072915154, 0.06685501270114938, 0.10734138270054014, 1.1922852176762284, 1.4145102229274744, 1.5987556877054352, 1.9933455063678573, 0.08428996265822372, 1.8789549890638655, 1.6219018898674153, 0.08596166589102136, 0.9240645620717803, 0.42357405673655757, 4.0277599340967605]
RIDGE_W = [0.17208001971943623, -0.015625670287827617, 0.04511172312659317, -0.06348132476157708, -0.15992593885082204, -0.06300210556405515, 0.13221959630376018, 0.09239762982969395, 0.09304317146888695, -0.05135430878302813, -0.03796479552137116, 0.029184980295887765, 0.22583544204354802, -0.10631000019777805, -0.008650492486730246, 0.24780411744432518, -0.005702917672928314, -0.06859501920078535, 0.10118067380772719, 0.11200824694013493, -0.003861639785462571, -0.030742415528671827, -0.06837242623884016, 0.2937973937413449, 0.057485520747298874, 0.14354833068381176, 0.09784050190765807, -0.4054440079572054, 0.09201967011888944, -0.0010956679270818775, 0.022270219067423665, -0.08435203221140024, 0.0766970799855976, 0.07421569774392539, -0.1606872125084605, 0.03043470027455524, 0.37585423827409575, 0.2567153030104703, -0.10721633174508455, 0.011922151876434244, 0.5334365895928481, -0.1993145125438672, -0.06348132476158815, -0.10963212671740583, 0.0665592290676172, -0.005702917672928174]
P_FLOOR = 0.15
EMPTY_DRIFT = -0.008
EMPTY_MEDR = -0.012


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _logslope(d, days):
    """Log-linear slope (and R^2) of daily visits over the last `days` days,
    using only days with visits > 0."""
    n = len(d)
    pts = [(i, math.log(d[i] + 1)) for i in range(max(0, n - days), n) if d[i] > 0]
    if len(pts) < 3:
        return 0.0, 0.0
    mx = _mean([x for x, _ in pts])
    my = _mean([y for _, y in pts])
    den = sum((x - mx) ** 2 for x, _ in pts)
    if den <= 0:
        return 0.0, 0.0
    a = sum((x - mx) * (y - my) for x, y in pts) / den
    b = my - a * mx
    ssr = sum((y - (a * x + b)) ** 2 for x, y in pts)
    sst = sum((y - my) ** 2 for _, y in pts)
    return a, (1.0 - ssr / sst) if sst > 0 else 0.0


def platform_stats(games):
    """Whole-platform drift: log-slope of the total daily visits of the
    established (ineligible) games; plus the median per-game 14-day slope."""
    tot = [0] * 14
    for g in games:
        if g.get("visits", 0) >= 25000:
            dv = g.get("daily_visits") or []
            for i, v in enumerate(dv[:14]):
                tot[i] += v
    if max(tot) <= 0:
        drift = 0.0
    else:
        drift, _ = _logslope(tot, 14)
    slopes = []
    for g in games:
        if g.get("visits", 0) < 25000:
            r, _ = _logslope(g.get("daily_visits") or [], 14)
            slopes.append(r)
    return drift, _median(slopes)


def features(g, drift, med_log_l3):
    d = list(g.get("daily_visits") or [])
    n = len(d)
    nz = sum(1 for v in d if v > 0)
    last3 = _mean(d[-3:]) if n else 0.0
    last7 = _mean(d[-7:]) if n else 0.0
    first7 = _mean(d[:7]) if n else 0.0
    first3 = _mean(d[:3]) if n else 0.0
    med7 = _median(d[-7:]) if n else 0.0
    mx = max(d) if d else 0
    r14, fit14 = _logslope(d, 14)
    r7, fit7 = _logslope(d, 7)
    visits = g.get("visits", 0) or 0
    fav = (g.get("favorites", 0) or 0) / max(1, visits)
    sess = g.get("avg_session_min", 0) or 0
    days = max(1, g.get("days_since_release", 1) or 1)
    newl = 1.0 if nz <= 5 else 0.0
    ups = 0.0
    if n >= 2:
        ups = sum(1 for i in range(max(0, n - 7), n - 1) if d[i + 1] > d[i]) / 7.0
    amax = d.index(mx) if d else 0
    dsm = (n - 1 - amax) if n else 0
    log_l3 = math.log(last3 + 1)
    # Extra features for the ridge model (same definitions as fitted):
    # projected 30-day total from the last-3-day level and the growth slope,
    # the daily multiple the game still needs, and fresh-launch shape.
    nz_idx = [i for i, v in enumerate(d) if v > 0]
    r_proj = 0.5 * (r7 + r14)
    if r_proj > 0.20:
        r_proj = 0.20
    elif r_proj < -0.02:
        r_proj = -0.02
    if r_proj > 0.005:
        proj30v = last3 * (math.exp(30 * r_proj) - 1) / (math.exp(r_proj) - 1)
    else:
        proj30v = 30.0 * last3
    if proj30v > 3e6:
        proj30v = 3e6
    if len(nz_idx) >= 3:
        mx_nz = sum(nz_idx) / len(nz_idx)
        log_nz = [math.log(d[i] + 1) for i in nz_idx]
        my_nz = sum(log_nz) / len(log_nz)
        den_nz = sum((x - mx_nz) ** 2 for x in nz_idx)
        nz_slope = (sum((x - mx_nz) * (y - my_nz)
                        for x, y in zip(nz_idx, log_nz)) / den_nz) \
            if den_nz > 0 else 0.0
    else:
        nz_slope = 0.0
    first_nz = d[nz_idx[0]] if nz_idx else 0
    return {
        "logL3": log_l3,
        "logL7": math.log(last7 + 1),
        "relL3": log_l3 - med_log_l3,
        "r14": r14,
        "r7": r7,
        "r14sq": r14 * r14,
        "r14pos": max(0.0, r14 - 0.08),
        "r14neg": min(0.0, r14),
        "fit14": fit14,
        "fit7": fit7,
        "spike": mx / max(1, med7),
        "last_over_max": (d[-1] if d else 0) / max(1, mx),
        "last3_over_max": last3 / max(1, mx),
        "fav": fav,
        "sess": sess,
        "logdays": math.log(days),
        "nz": nz,
        "drift": drift,
        "drift_x_r": drift * r14,
        "drift_x_L": drift * log_l3,
        "logneed": math.log(max(1, 100000 - visits)),
        "ratio": last7 / max(1, first7),
        "l3_over_f3": last3 / max(1, first3),
        "newlaunch": newl,
        "fav_x_new": fav * newl,
        "sess_x_new": sess * newl,
        "logL3_x_new": log_l3 * newl,
        "logdays_x_new": math.log(days) * newl,
        "frac_up": ups,
        "days_since_max": dsm,
        "max_recent": 1.0 if dsm <= 2 else 0.0,
        "logL3_x_r": log_l3 * r14,
        "fav_x_r": fav * r14,
        "sess_x_r": sess * r14 / 20.0,
        "accel": r7 - r14,
        "momentum": (d[-1] if d else 0) / max(1, last7),
        "logfav": math.log((g.get("favorites", 0) or 0) + 1),
        "lifetime_avg": math.log(visits / max(1, days) + 1),
        "l3_over_lifetime": last3 / max(1, visits / max(1, days)),
        "sess_x_fav": sess * fav / 10.0,
        "proj30": math.log(max(1.0, visits + proj30v) / 100000.0),
        "need_mult": math.log(max(1.0, (100000 - visits) / 30.0)
                              / max(1.0, last3)),
        "nz_slope": nz_slope,
        "launch_growth": math.log(last3 / max(1.0, first_nz)) if nz_idx else 0.0,
        "last_over_l3": (d[-1] if d else 0) / max(1.0, last3),
        "nz_age": (n - 1 - nz_idx[0]) if nz_idx else 0,
    }


def _prob(feat, model):
    z = model["intercept"]
    mu = model["mu"]
    sd = model["sd"]
    w = model["weights"]
    for j, k in enumerate(KEYS):
        zj = (feat[k] - mu[j]) / sd[j]
        if zj > 15.0:
            zj = 15.0
        elif zj < -15.0:
            zj = -15.0
        z += w[j] * zj
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    e = math.exp(z)
    return e / (1.0 + e)


def _ridge_prob(feat):
    """P(final visits >= 100,000) from the ridge model on log final visits,
    with a normal residual model of standard deviation RIDGE_SIGMA."""
    pred = RIDGE_YM
    mu = RIDGE_MU
    sd = RIDGE_SD
    w = RIDGE_W
    for j, k in enumerate(RIDGE_KEYS):
        zj = (feat[k] - mu[j]) / sd[j]
        if zj > 15.0:
            zj = 15.0
        elif zj < -15.0:
            zj = -15.0
        pred += w[j] * zj
    z = (pred - math.log(100000.0)) / RIDGE_SIGMA
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def rank_snapshot(snap):
    games = snap.get("games") or []
    drift, medr = platform_stats(games)
    elig = [g for g in games if (g.get("visits", 0) or 0) < 25000]
    if not elig:
        return []
    med_log_l3 = _median([math.log(_mean((g.get("daily_visits") or [])[-3:]) + 1)
                          for g in elig])
    scored = []
    for g in elig:
        f = features(g, drift, med_log_l3)
        p_all = _prob(f, MODELS["all"])
        p_sub = _prob(f, MODELS["est"] if f["nz"] > 5 else MODELS["new"])
        p_log = 0.5 * (p_all + p_sub)
        p = 0.5 * p_log + 0.5 * _ridge_prob(f)
        scored.append((p, str(g.get("id"))))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored:
        return []
    if drift < EMPTY_DRIFT and medr < EMPTY_MEDR:
        return []
    k = sum(1 for p, _ in scored if p >= P_FLOOR)
    k = max(0, min(10, k))
    return [gid for _, gid in scored[:k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    args = sys.argv[1:]
    if args:
        p = args[0]
        if os.path.isfile(p):
            in_files = [p]
            in_dir = os.path.dirname(os.path.abspath(p))
        else:
            in_dir = p
            in_files = []
        if len(args) > 1:
            out_dir = args[1]
    else:
        in_files = []
    if not in_files:
        try:
            names = sorted(os.listdir(in_dir))
        except OSError:
            names = []
        in_files = [os.path.join(in_dir, nm) for nm in names
                    if nm.endswith(".in") and os.path.isfile(os.path.join(in_dir, nm))]
    if not in_files:
        # Fallback: a single snapshot on stdin is not part of the contract,
        # but never crash without writing an answer.
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError:
            pass
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for path in in_files:
        stem = os.path.basename(path)
        if stem.endswith(".in"):
            stem = stem[:-3]
        try:
            with open(path, "r", encoding="utf-8") as fh:
                snap = json.load(fh)
        except Exception:
            snap = {"games": []}
        try:
            ranked = rank_snapshot(snap)
        except Exception:
            ranked = []
        out_path = os.path.join(out_dir, stem + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
