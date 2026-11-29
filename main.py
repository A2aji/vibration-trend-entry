import json, math, os
from statistics import median

LV = math.log(1.10)  # sustained-elevation gate in log space


def med(xs):
    return median(xs) if xs else 0.0


def floor_cut(vs):
    """Inactive floor readings form a low cluster separated by a big log-gap."""
    s = sorted(vs)
    m = med(s)
    best, cut = 1.5, None
    for a, b in zip(s, s[1:]):
        if b >= m or a <= 0:
            continue
        r = b / a
        if r > best:
            best, cut = r, a
    # lower cluster must sit well below the overall median
    if cut is not None and cut <= 0.5 * m:
        return cut
    return None


def deglitch(ts, vs):
    """Drop isolated spikes: far (2x) from the median of both neighbours."""
    n = len(vs)
    keep_t, keep_v = [], []
    for i in range(n):
        pre = vs[max(0, i - 4):i]
        nxt = vs[i + 1:i + 5]
        if pre and nxt:
            pm, nm = med(pre), med(nxt)
            if vs[i] > 2 * max(pm, nm) or vs[i] < 0.5 * min(pm, nm):
                continue
        keep_t.append(ts[i])
        keep_v.append(vs[i])
    return keep_t, keep_v


def win_med(ts, vs, t0, t1, cap=15):
    xs = [x for tt, x in zip(ts, vs) if t0 <= tt < t1]
    return med(xs[-cap:]) if xs else None


def classify(t, v):
    cut = floor_cut(v)
    at = [tt for tt, x in zip(t, v) if cut is None or x > cut]
    av = [x for x in v if cut is None or x > cut]
    n = len(at)
    # Rules A / B (glitches count, floor excluded)
    if n < 15 or (n and at[-1] - at[0] < 14):
        return "insufficient_data", None
    ct, cv = deglitch(at, av)
    cl = [math.log(x) for x in cv]
    m = len(ct)
    # Stage 1: argmax jump scan. For each candidate split compare the
    # median of the 5 readings after vs the 5 before; onset is the
    # split with the largest jump, subject to the sustained checks
    # below. A jump profile (not a fixed level threshold) stops gradual
    # pre-onset drift from tripping the scan early, and the 5-reading
    # medians stop dense sampling just after a step/ramp from pulling
    # a forward window across the true change. The gates are
    # deliberately spike-aware: a spike's late/tail medians recover to
    # baseline, so persistence (late/tail still elevated) OR recovery
    # (tail back at baseline) both count, once the 5 readings right
    # after the split are elevated above the 21-day baseline.
    onset = None
    cands = []
    for k in range(6, m - 6):
        if ct[-1] - ct[k] < 14:
            break
        pre = [cl[i] for i in range(k) if ct[k] - ct[i] <= 21]
        if len(pre) < 6 or ct[k - 1] - ct[k - len(pre)] < 10:
            continue
        cands.append((med(cl[k:k + 5]) - med(cl[k - 5:k]), k, med(pre)))
    if cands:
        jmx, k, pm = max(cands)
        if jmx >= 0.08:
            late = win_med(ct, cl, ct[k] + 7, ct[k] + 28)
            tail_all = med(cl[-max(5, m // 5):])
            near = med(cl[k:k + 5]) - pm >= LV
            persist = (late is not None and late - pm >= LV) or tail_all - pm >= LV
            recovered = abs(tail_all - pm) < 0.5 * LV
            if near and (persist or recovered):
                onset = k
    # Stage 2: slow rise with no sharp jump. Segmented log-linear fit:
    # pick the break minimising total SSE, require a real slope increase.
    if onset is None:
        best = None
        for k in range(15, m - 14):
            if ct[k - 1] - ct[0] < 10 or ct[-1] - ct[k] < 14:
                continue
            sse = 0.0
            slopes = []
            for a, b in ((0, k), (k, m)):
                xs, ys = ct[a:b], cl[a:b]
                mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
                den = sum((x - mx) ** 2 for x in xs)
                sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0
                slopes.append(sl)
                sse += sum((y - (my + sl * (x - mx))) ** 2 for x, y in zip(xs, ys))
            if best is None or sse < best[0]:
                best = (sse, k, slopes)
        if best is not None:
            _, k, (s0, s1) = best
            # single-line SSE for comparison
            mx, my = sum(ct) / m, sum(cl) / m
            den = sum((x - mx) ** 2 for x in ct)
            sl = sum((x - mx) * (y - my) for x, y in zip(ct, cl)) / den if den else 0.0
            sse1 = sum((y - (my + sl * (x - mx))) ** 2 for x, y in zip(ct, cl))
            if s1 - s0 >= 0.008 and s1 >= 0.008 and best[0] < 0.75 * sse1:
                onset = k
    if onset is not None:
        pre_med = med(cv[max(0, onset - 15):onset])
        post_v, post_t = cv[onset:], ct[onset:]
        # peak = max 7-reading rolling median; end = last fifth
        pk = max((med(post_v[i:i + 7]) for i in range(0, max(1, len(post_v) - 6))), default=0)
        en = med(post_v[-max(5, len(post_v) // 5):])
        # plateau test: last quarter of post span vs previous quarter
        span = post_t[-1] - post_t[0]
        q3 = med([x for tt, x in zip(post_t, post_v) if post_t[0] + 0.5 * span <= tt < post_t[0] + 0.75 * span])
        q4 = med([x for tt, x in zip(post_t, post_v) if tt >= post_t[0] + 0.75 * span])
        o = (ct[onset - 1] + ct[onset]) / 2
        if pk / max(en, 1e-12) >= 1.30 and pk / pre_med >= 1.30 and en / pre_med <= 1.6:
            return "spike_recovery", o
        if q3 and q4 and q4 / q3 >= 1.15:
            return "sustained_rise", o
        return "step_stable", o
    # Rule C: 2-5 elevated readings only at the very end, spanning < 7 days.
    base = med(cv[:-6]) if m > 6 else med(cv)
    tail_n = 0
    for x in reversed(cv):
        if x >= 1.15 * base:
            tail_n += 1
        else:
            break
    if 2 <= tail_n <= 5:
        ft = ct[m - tail_n]
        lp = max([tt for tt in at if tt < ft], default=None)
        if lp is not None and at[-1] - (lp + ft) / 2 < 7:
            # guards: decaying transient, or return to an earlier high regime
            tv = cv[m - tail_n:]
            decaying = med(tv[-2:]) < 0.9 * med(tv[:2])
            earlier = any(med(cv[i:i + 5]) >= 0.9 * med(tv) for i in range(0, max(1, m - tail_n - 4)))
            if not decaying and not earlier:
                return "insufficient_data", None
    return "no_change", None


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for name in sorted(os.listdir(ind)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(ind, name), encoding="utf-8") as f:
            d = json.load(f)
        lab, on = classify(d["timestamps"], d["values"])
        if on is not None:
            on = min(max(on, d["timestamps"][0]), d["timestamps"][-1])
            on = round(on, 4)
        with open(os.path.join(outd, name[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": lab, "onset_time": on}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
