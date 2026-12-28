"""Simulations for long-range first-passage percolation with weights |e|^4 E_e.

Compiles sim.cpp, tests the sampler against a direct computation that keeps all
edges, runs the simulations and writes the TikZ figures to ../figs.

Needs Python 3 with numpy and a C++17 compiler.  `python check.py` runs
everything (about 40 minutes on three cores); raw output is kept in ../data and
reused on the next run.  `python check.py quick` is a few-minute version.
"""
import heapq
import math
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
QUICK = "quick" in sys.argv[1:]
OUT = os.path.join(HERE, "..", "figs")
DATA = os.path.join(HERE, "..", "data_quick" if QUICK else "data")
SIM = os.path.join(HERE, "sim")
WORKERS = 3

NS = [2 ** k for k in (8, 10, 12, 14)] if QUICK else [2 ** k for k in (8, 10, 12, 14, 16, 18)]
REPS = {n: (600 if QUICK else (9000 if n <= 2 ** 14 else 4500)) for n in NS}
DS = [4, 16, 64, 256] if QUICK else [4, 16, 64, 256, 1024]


def run(args, name):
    path = os.path.join(DATA, name + ".txt")
    if not os.path.exists(path):
        if os.path.exists(os.path.join(HERE, "STOP")):
            raise SystemExit("stopped: the file code/STOP exists")
        out = subprocess.run([SIM] + [str(a) for a in args], check=True, capture_output=True, text=True).stdout
        with open(path + ".part", "w") as fh:
            fh.write(out)
        os.replace(path + ".part", path)
    with open(path) as fh:
        return [line.split() for line in fh]


# ---------------------------------------------------------------- the sampler

def direct(n, rng):
    """D_n with every edge of [0,n] sampled; no pruning."""
    w = [[0.0] * (n + 1) for _ in range(n + 1)]
    for a in range(n + 1):
        for b in range(a + 1, n + 1):
            w[a][b] = w[b][a] = (b - a) ** 4 * rng.expovariate(1.0)
    dist = [math.inf] * (n + 1)
    dist[0] = 0.0
    todo = [(0.0, 0)]
    while todo:
        c, v = heapq.heappop(todo)
        if c > dist[v]:
            continue
        if v == n:
            return c
        for u in range(n + 1):
            if u != v and c + w[v][u] < dist[u]:
                dist[u] = c + w[v][u]
                heapq.heappush(todo, (dist[u], u))
    return dist[n]


def test_sampler():
    n, reps = 30, (4000 if QUICK else 20000)
    rng = random.Random(1)
    a = np.array([direct(n, rng) for _ in range(reps)])
    b = np.array([float(r[0]) for r in run(["seg", n, reps, 2], "test_seg")])
    z_mean = (a.mean() - b.mean()) / math.sqrt(a.var() / reps + b.var() / reps)
    qa, qb = np.quantile(a, [0.1, 0.5, 0.9]), np.quantile(b, [0.1, 0.5, 0.9])
    print("sampler test n=%d, %d runs: mean %.4f (all edges) %.4f (sampled), z=%.2f" % (n, reps, a.mean(), b.mean(), z_mean))
    print("  variance %.3f %.3f; quantiles %s %s" % (a.var(), b.var(), np.round(qa, 2), np.round(qb, 2)))
    assert abs(z_mean) < 4
    assert abs(a.var() / b.var() - 1) < 0.12


# ---------------------------------------------------------------- exact moments

def saving_moments(n, mu):
    """E and Var of (mu d - d^4 E)_+ for d = 0..n (d < 2 set to 0)."""
    d = np.arange(n + 1, dtype=float)
    d[:2] = 2.0
    t = mu / d ** 3
    small = t < 1e-2
    m1 = np.where(small, t ** 2 / 2 - t ** 3 / 6 + t ** 4 / 24, t + np.expm1(-t))
    m2 = np.where(small, t ** 3 / 3 - t ** 4 / 12 + t ** 5 / 60, t ** 2 - 2 * t - 2 * np.expm1(-t))
    ey = d ** 4 * m1
    vy = d ** 8 * m2 - ey ** 2
    ey[:2] = vy[:2] = 0.0
    return ey, vy


def var_saving(n, mu, lo=2, hi=None):
    hi = n if hi is None else min(hi, n)
    _, vy = saving_moments(n, mu)
    d = np.arange(lo, hi + 1)
    return float(np.sum((n - d + 1) * vy[lo:hi + 1]))


# ---------------------------------------------------------------- simulations

def cost_per_edge():
    n, reps = (2 ** 16, 60) if QUICK else (2 ** 19, 300)
    a = np.array([float(r[0]) for r in run(["seg", n, reps, 3], "mu_small")])
    b = np.array([float(r[0]) for r in run(["seg", 2 * n, reps, 4], "mu_large")])
    mu = (b.mean() - a.mean()) / n
    se = math.sqrt(a.var(ddof=1) / reps + b.var(ddof=1) / reps) / n
    print("mu = %.5f +- %.5f  (from n = %d and %d)" % (mu, se, n, 2 * n))
    return mu, se


def main_runs(n, mu):
    chunk = REPS[n] // WORKERS
    jobs = [(["main", n, chunk, 1000 * n + j, "%.5f" % mu], "main_%d_%d" % (n, j)) for j in range(WORKERS)]
    with ThreadPoolExecutor(WORKERS) as pool:
        outs = list(pool.map(lambda job: run(*job), jobs))
    rows, counts = [], {}
    for out in outs:
        for r in out:
            if r[0] == "R":
                rows.append([float(x) for x in r[1:]])
            else:
                counts[int(r[1])] = counts.get(int(r[1]), 0.0) + float(r[2]) / WORKERS
    a = np.array(rows)
    return dict(D=a[:, 0], T=a[:, 1], P=a[:, 2], Pm=a[:, 3], S=a[:, 4], blocks=a[:, 5:], counts=counts)


def thresholds(mu):
    res = {}
    for d in DS:
        n, reps = max(8 * d, 512), (500 if QUICK else 4000)
        a = np.array([[float(x) for x in r] for r in run(["thresh", n, reps, 7 + d, d], "thresh_%d" % d)])
        A, H, S = a[:, 0], a[:, 1], a[:, 2]
        assert np.all(A >= -1e-6) and np.all(A <= H + 1e-6) and np.all(H <= S + 1e-6)
        res[d] = A
    return res


# ---------------------------------------------------------------- drawing

def f(x):
    return "%.3f" % x


def save(name, body):
    with open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8") as fh:
        fh.write(body)


def pic(lines, options=""):
    return "\\begin{tikzpicture}[%s]\n%s\n\\end{tikzpicture}\n" % (options, "\n".join(lines))


def poly(points, style):
    return "\\draw[%s] %s;" % (style, " -- ".join("(%s,%s)" % (f(x), f(y)) for x, y in points))


def text(x, y, t, opt=""):
    return "\\node[%s] at (%s,%s) {%s};" % (opt or "font=\\footnotesize", f(x), f(y), t)


def rect(x0, y0, x1, y1, style):
    return "\\path[%s] (%s,%s) rectangle (%s,%s);" % (style, f(x0), f(y0), f(x1), f(y1))


def dot(x, y, style="black", r=0.055):
    return "\\fill[%s] (%s,%s) circle (%s);" % (style, f(x), f(y), r)


class Axes:
    """A framed plot of width w and height h with its lower left corner at (x0, 0)."""

    def __init__(self, xlim, ylim, xticks, yticks, xlabel, ylabel, w=10.0, h=6.0, x0=0.0):
        self.xlim, self.ylim, self.w, self.h, self.x0 = xlim, ylim, w, h, x0
        L = [rect(x0, 0, x0 + w, h, "draw=black!60")]
        for v, lab in xticks:
            L.append(poly([(self.X(v), 0), (self.X(v), -0.08)], "black!60"))
            L.append(text(self.X(v), -0.1, lab, "below,font=\\scriptsize"))
        for v, lab in yticks:
            L.append(poly([(x0, self.Y(v)), (x0 - 0.08, self.Y(v))], "black!60"))
            L.append(text(x0 - 0.1, self.Y(v), lab, "left,font=\\scriptsize"))
        L.append(text(x0 + w / 2, -0.75, xlabel))
        L.append(text(x0 - 1.15, h / 2, ylabel, "rotate=90,font=\\footnotesize"))
        self.L = L

    def X(self, v):
        return self.x0 + self.w * (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0])

    def Y(self, v):
        return self.h * (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0])

    def line(self, xs, ys, style):
        pts = [(self.X(a), self.Y(b)) for a, b in zip(xs, ys)
               if self.ylim[0] <= b <= self.ylim[1] and self.xlim[0] <= a <= self.xlim[1]]
        self.L.append(poly(pts, style))

    def points(self, xs, ys, style, err=None, r=0.06):
        for i, (a, b) in enumerate(zip(xs, ys)):
            if err is not None:
                self.L.append(poly([(self.X(a), self.Y(b - err[i])), (self.X(a), self.Y(b + err[i]))], style))
            self.L.append(dot(self.X(a), self.Y(b), style, r))

    def legend(self, x, y, entries):
        for i, (style, label) in enumerate(entries):
            yy = y - 0.45 * i
            if style.startswith("dot:"):
                self.L.append(dot(x + 0.3, yy, style[4:], 0.06))
            else:
                self.L.append(poly([(x, yy), (x + 0.6, yy)], style))
            self.L.append(text(x + 0.7, yy, label, "right,font=\\scriptsize"))


def nice_ticks(lo, hi, step, fmt="%g"):
    k = math.ceil(lo / step - 1e-9)
    out = []
    while k * step <= hi + 1e-9:
        out.append((k * step, fmt % (k * step)))
        k += 1
    return out


def pow_ticks(ks):
    return [(k * math.log(2), "$2^{%d}$" % k) for k in ks]


BLUE, RED, GREEN, GREY = "blue!70!black", "red!75!black", "green!45!black", "black!45"


def fig_realisation():
    n = 120
    out = run(["path", n, 1, 11], "path")
    used = [(int(r[1]), int(r[2])) for r in out if r[0] == "G"]
    cheap = [(int(r[1]), int(r[2])) for r in out if r[0] == "E"]
    s = 12.0 / n
    L = [poly([(0, 0), (12, 0)], "black!30")]

    def arc(a, b, style, sign):
        a, b = min(a, b), max(a, b)
        rx = (b - a) * s / 2
        ry = 0.32 * math.sqrt(b - a) * (1 if b - a > 1 else 0)
        if b - a == 1:
            return poly([(a * s, 0), (b * s, 0)], style)
        return "\\draw[%s] (%s,0) arc [start angle=180, end angle=%d, x radius=%s, y radius=%s];" % (
            style, f(a * s), 0 if sign > 0 else 360, f(rx), f(ry))

    for a, b in cheap:
        L.append(arc(a, b, GREY, -1))
    for a, b in used:
        L.append(arc(a, b, RED + ",very thick", 1))
    for i in range(0, n + 1, 20):
        L.append(dot(i * s, 0, "black", 0.04))
        L.append(text(i * s, -0.05, "$%d$" % i, "below,font=\\scriptsize,fill=white,inner sep=1pt"))
    save("realisation", pic(L))
    return dict(cheap=len(cheap), used=len([1 for a, b in used if abs(a - b) > 1]),
                D=float(out[0][1]), S=float(out[0][2]))


def fig_price(mu, thr):
    d = DS[2]
    A = thr[d]
    a, b = float(np.quantile(A, 0.25)), float(np.quantile(A, 0.8))
    top = 1.45 * b
    ax = Axes((0, top), (0, top), nice_ticks(0, top, 20), nice_ticks(0, top, 20),
              "$W_e$", "$D_n(W_e)-D_n(0)$", w=7.5, h=5.0)
    for v, col in ((b, BLUE), (a, RED)):
        ax.line([0, v, top], [0, v, v], col + ",very thick")
        ax.line([v, v], [0, v], col + ",dashed")
    ax.line([mu * d, mu * d], [0, top], "black!60,dotted,thick")
    ax.L.append(text(ax.X(mu * d), 5.0, "$\\mu|e|$", "above,font=\\scriptsize"))
    ax.L.append(text(ax.X(a), 0.15, "$A_e$", "right,font=\\scriptsize,text=black"))
    save("price", pic(ax.L))
    return dict(d=d, a=a, b=b)


def fig_mean(res, mu):
    xs = [math.log(n) for n in NS]
    ys = [res[n]["D"].mean() / n for n in NS]
    er = [2 * res[n]["D"].std() / n / math.sqrt(len(res[n]["D"])) for n in NS]
    zs = [res[n]["T"].mean() / n for n in NS]
    ez = [2 * res[n]["T"].std() / n / math.sqrt(len(res[n]["T"])) for n in NS]
    lo, hi = min(zs + ys) - 0.004, max(zs + ys) + 0.004
    ax = Axes((xs[0] - 0.4, xs[-1] + 0.4), (lo, hi), pow_ticks([int(round(math.log2(n))) for n in NS]),
              nice_ticks(lo, hi, 0.005 if hi - lo < 0.04 else 0.01, "%.3f"), "$n$", "mean cost divided by $n$")
    ax.line([ax.xlim[0], ax.xlim[1]], [mu, mu], "black!60,dashed")
    ax.points(xs, ys, BLUE, er)
    ax.points(xs, zs, RED, ez)
    ax.legend(6.3, 5.5, [("dot:" + BLUE, "$\\mathbb{E}D_n/n$ (paths kept in the segment)"),
                         ("dot:" + RED, "$\\mathbb{E}T_n/n$ (paths allowed outside)"),
                         ("black!60,dashed", "the estimate of $\\mu$")])
    save("mean", pic(ax.L))


def var_se(x):
    x = x - x.mean()
    return math.sqrt(max((x ** 4).mean() - (x ** 2).mean() ** 2, 0.0) / len(x))


def fig_variance(res, mu):
    xs = [math.log(n) for n in NS]
    vt = [res[n]["T"].var(ddof=1) / n for n in NS]
    et = [2 * var_se(res[n]["T"]) / n for n in NS]
    vp = [res[n]["P"].var(ddof=1) / n for n in NS]
    ep = [2 * var_se(res[n]["P"]) / n for n in NS]
    fine = [2 ** (k / 4) for k in range(30, int(4 * math.log2(NS[-1])) + 3)]
    exact = [var_saving(int(n), mu) / int(n) for n in fine]
    hi = 1.08 * max(vt + vp + exact)
    ax = Axes((xs[0] - 0.4, xs[-1] + 0.4), (0, hi), pow_ticks([int(round(math.log2(n))) for n in NS]),
              nice_ticks(0, hi, 0.5 if hi > 2 else 0.25), "$n$", "variance divided by $n$")
    slope = mu ** 3 / 3
    base = vt[-1] - slope * xs[-1]
    ax.line([ax.xlim[0], ax.xlim[1]], [base + slope * ax.xlim[0], base + slope * ax.xlim[1]], "black!60,dashed")
    ax.line([math.log(int(n)) for n in fine], exact, GREEN + ",thick")
    ax.points(xs, vt, RED, et)
    ax.points(xs, vp, GREEN, ep)
    ax.legend(0.3, 5.6, [("dot:" + RED, "$\\mathrm{Var}(T_n)/n$, simulated"),
                         ("dot:" + GREEN, "$\\mathrm{Var}(P_{n,n})/n$, simulated"),
                         (GREEN + ",thick", "$\\mathrm{Var}(P_{n,n})/n$, computed exactly"),
                         ("black!60,dashed", "a line of slope $\\mu^3/3$")])
    save("variance", pic(ax.L))
    fit = np.polyfit(xs, vt, 1)
    return dict(vt=vt, vp=vp, et=et, slope_fit=float(fit[0]), slope=slope)


def fig_remainder(res, mu):
    xs = [math.log(n) for n in NS]
    rem, er, vt = [], [], []
    for n in NS:
        r = res[n]
        v = (r["T"] - r["T"].mean()) + (r["P"] - r["P"].mean())
        rem.append((v ** 2).mean() / n)
        er.append(2 * var_se(v) / n)
        vt.append(r["T"].var(ddof=1) / n)
    hi = 1.15 * max(vt)
    ax = Axes((xs[0] - 0.4, xs[-1] + 0.4), (0, hi), pow_ticks([int(round(math.log2(n))) for n in NS]),
              nice_ticks(0, hi, 0.5 if hi > 2 else 0.25), "$n$", "second moment divided by $n$")
    ax.line(xs, vt, RED)
    ax.points(xs, vt, RED)
    ax.line(xs, rem, BLUE)
    ax.points(xs, rem, BLUE, er)
    ax.legend(0.3, 5.6, [("dot:" + RED, "$\\mathbb{E}\\,\\overline{T}_n^{\\,2}/n$"),
                         ("dot:" + BLUE, "$\\mathbb{E}\\,(\\overline{T}_n+\\overline{P}_{n,n})^2/n$")])
    save("remainder", pic(ax.L))
    return dict(rem=rem)


def fig_scatter(res):
    n = NS[-1]
    r = res[n]
    x = -(r["P"] - r["P"].mean()) / math.sqrt(n)
    y = (r["T"] - r["T"].mean()) / math.sqrt(n)
    lim = math.ceil(np.quantile(np.abs(np.concatenate([x, y])), 0.999))
    ax = Axes((-lim, lim), (-lim, lim), nice_ticks(-lim, lim, max(1, lim // 3)),
              nice_ticks(-lim, lim, max(1, lim // 3)),
              "$-\\overline{P}_{n,n}/\\sqrt{n}$", "$\\overline{T}_n/\\sqrt{n}$", w=6.0, h=6.0)
    ax.Y = lambda v: 6.0 * (v + lim) / (2 * lim)
    for a, b in list(zip(x, y))[:1500]:
        if abs(a) < lim and abs(b) < lim:
            ax.L.append(dot(ax.X(a), ax.Y(b), BLUE + ",opacity=0.45", 0.03))
    ax.line([-lim, lim], [-lim, lim], "black!70,dashed")
    save("scatter", pic(ax.L))
    return dict(corr=float(np.corrcoef(x, y)[0, 1]), lim=lim, outside=int(np.sum((np.abs(x) >= lim) | (np.abs(y) >= lim))))


def fig_blocks(res, mu):
    n = NS[-1]
    K = int(math.log2(n))
    ks = list(range(1, K))
    exact = [var_saving(n, mu, 2 ** k, 2 ** (k + 1) - 1) / n for k in ks]
    # A block is plotted only if the runs can be expected to contain at least 30
    # of its edges with a positive saving; longer edges are too rare to measure.
    reps = len(res[n]["T"])
    events = [reps * sum((n - d + 1) * -math.expm1(-mu / d ** 3) for d in range(2 ** k, 2 ** (k + 1))) for k in ks]
    seen = [k for k, e in zip(ks, events) if e >= 30]
    sim = [res[n]["blocks"][:, k - 1].var(ddof=1) / n for k in seen]
    err = [2 * var_se(res[n]["blocks"][:, k - 1]) / n for k in seen]
    level = mu ** 3 * math.log(2) / 3
    hi = 1.6 * level
    ax = Axes((0, K), (0, hi), nice_ticks(1, K - 1, 2 if K > 10 else 1), nice_ticks(0, hi, 0.04, "%.2f"),
              "$k$ (edges of length between $2^k$ and $2^{k+1}$)", "variance of the block, divided by $n$")
    ax.L.append(rect(ax.X(0), 0, ax.X(K / 2), ax.h, "fill=blue!8"))
    ax.L.append(rect(ax.x0, 0, ax.x0 + ax.w, ax.h, "draw=black!60"))
    ax.line([0, K], [level, level], "black!60,dashed")
    ax.line(ks, exact, GREEN + ",thick")
    ax.points(seen, sim, BLUE, [max(0.0, min(e, hi - s)) for e, s in zip(err, sim)])
    ax.legend(5.6, 1.9, [("dot:" + BLUE, "simulated"), (GREEN + ",thick", "computed exactly"),
                         ("black!60,dashed", "$\\mu^3(\\log 2)/3$")])
    ax.L.append(text(ax.X(K / 4), 5.6, "length $<\\sqrt{n}$"))
    ax.L.append(text(ax.X(3 * K / 4), 5.6, "length $>\\sqrt{n}$"))
    save("blocks", pic(ax.L))
    return dict(n=n, exact=exact, sim=sim, level=level)


def fig_hist(res):
    n = NS[-1]
    r = res[n]
    L, stats = [], {}
    for x0, key, label in ((0.0, "P", "$\\overline{P}_{n,n}/\\sigma(P_{n,n})$"),
                           (7.6, "T", "$\\overline{T}_n/\\sigma(T_n)$")):
        v = (r[key] - r[key].mean()) / r[key].std()
        edges = np.linspace(-4, 4, 41)
        h, _ = np.histogram(v, bins=edges)
        dens = h / len(v) / 0.2
        ax = Axes((-4, 4), (0, 0.65), nice_ticks(-4, 4, 2), nice_ticks(0, 0.6, 0.2), label, "density",
                  w=5.8, h=4.6, x0=x0)
        for a, y in zip(edges[:-1], dens):
            ax.L.append(rect(ax.X(a), 0, ax.X(a + 0.2), ax.Y(min(y, 0.65)), "fill=blue!30,draw=blue!60"))
        xs = np.linspace(-4, 4, 161)
        ax.line(xs, np.exp(-xs ** 2 / 2) / math.sqrt(2 * math.pi), "black!60,thick,dashed")
        ax.line(xs, np.exp(-xs ** 2) / math.sqrt(math.pi), RED + ",very thick")
        L += ax.L
        q = np.quantile(v, [0.25, 0.75])
        stats[key] = dict(iqr_over_normal=float((q[1] - q[0]) / 1.34898), beyond4=int(np.sum(np.abs(v) >= 4)),
                          max=float(v.max()), min=float(v.min()), skew=float((v ** 3).mean()))
    save("hist", pic(L))
    return stats


def fig_lengths(res, mu):
    n = NS[-1]
    c = res[n]["counts"]
    bins = []
    k = 1
    while 2 ** k < 128:
        lo, hi = 2 ** k, 2 ** (k + 1)
        tot = sum(c.get(d, 0.0) for d in range(lo, hi)) / n / (hi - lo)
        ref = sum(mu * d ** -3 for d in range(lo, hi)) / (hi - lo)
        if tot > 0:
            bins.append((math.sqrt(lo * (hi - 1)), tot, ref))
        k += 1
    ds = [d for d in range(2, 9)]
    single = [(d, c.get(d, 0.0) / n) for d in ds]
    lg = math.log10
    ax = Axes((lg(1.7), lg(110)), (-7, -1), [(lg(v), "$%d$" % v) for v in (2, 4, 8, 16, 32, 64)],
              [(v, "$10^{%d}$" % v) for v in range(-7, 0)], "edge length $d$",
              "edges of length $d$ on the path, per unit length")
    xs = [2 * 1.1 ** i for i in range(42)]
    ax.line([lg(x) for x in xs], [lg(mu / x ** 3) for x in xs], "black!60,dashed")
    ax.points([lg(d) for d, v in single if v > 0], [lg(v) for d, v in single if v > 0], BLUE)
    ax.points([lg(b[0]) for b in bins if b[0] > 9], [lg(b[1]) for b in bins if b[0] > 9], RED)
    ax.legend(5.6, 5.5, [("dot:" + BLUE, "single lengths"), ("dot:" + RED, "averages over $[2^k,2^{k+1})$"),
                         ("black!60,dashed", "$\\mu d^{-3}$")])
    save("lengths", pic(ax.L))
    return dict(ratio={d: v / (mu * d ** -3) for d, v in single}, bins=[(b[0], b[1] / b[2]) for b in bins])


def fig_threshold(thr, mu):
    xs = [math.log2(d) for d in DS]
    ys = [((thr[d] - mu * d) ** 2).mean() / (d * math.log(d + 1)) for d in DS]
    er = [2 * ((thr[d] - mu * d) ** 2).std() / math.sqrt(len(thr[d])) / (d * math.log(d + 1)) for d in DS]
    r = [thr[d].mean() / (mu * d) for d in DS]
    ticks = [(math.log2(d), "$%d$" % d) for d in DS]
    a = Axes((1, xs[-1] + 1), (0, 1.3 * max(ys)), ticks,
             nice_ticks(0, 1.3 * max(ys), 0.1 if max(ys) < 0.6 else 0.5), "$|e|$",
             "$\\mathbb{E}(A_e-\\mu|e|)^2/(|e|\\log(|e|+1))$", w=5.6, h=4.6)
    a.line(xs, ys, BLUE)
    a.points(xs, ys, BLUE, er)
    b = Axes((1, xs[-1] + 1), (0.8, 1.2), ticks, nice_ticks(0.8, 1.2, 0.1, "%.1f"), "$|e|$",
             "$\\mathbb{E}A_e/(\\mu|e|)$", w=5.6, h=4.6, x0=8.0)
    b.line([1, xs[-1] + 1], [1, 1], "black!60,dashed")
    b.line(xs, r, RED)
    b.points(xs, r, RED)
    save("threshold", pic(a.L + b.L))
    return dict(ratio=ys, mean=r)


def fig_confined(res):
    xs = [math.log(n) for n in NS]
    g = [res[n]["D"] - res[n]["T"] for n in NS]
    assert all(np.all(v >= -1e-6) for v in g)
    ys = [v.mean() for v in g]
    er = [2 * v.std() / math.sqrt(len(v)) for v in g]
    hi = 1.3 * max(y + e for y, e in zip(ys, er))
    ax = Axes((xs[0] - 0.4, xs[-1] + 0.4), (0, hi), pow_ticks([int(round(math.log2(n))) for n in NS]),
              nice_ticks(0, hi, 0.1 if hi < 0.6 else (0.5 if hi < 3 else 1)), "$n$", "$\\mathbb{E}(D_n-T_n)$",
              w=8.0, h=4.5)
    ax.line(xs, ys, BLUE)
    ax.points(xs, ys, BLUE, er)
    save("confined", pic(ax.L))
    return dict(mean=ys, positive=[float(np.mean(v > 1e-6)) for v in g])


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(DATA, exist_ok=True)
    subprocess.run([os.environ.get("CXX", "c++"), "-O2", "-std=c++17", "-o", SIM, os.path.join(HERE, "sim.cpp")],
                   check=True)
    test_sampler()
    mu, _ = cost_per_edge()
    res = {}
    for n in NS:
        res[n] = main_runs(n, mu)
        r = res[n]
        print("n=%-7d runs=%d  ED/n=%.5f ET/n=%.5f VarT/n=%.4f VarD/n=%.4f VarP/n=%.4f exact=%.4f VarPm/n=%.4f"
              % (n, len(r["T"]), r["D"].mean() / n, r["T"].mean() / n, r["T"].var(ddof=1) / n,
                 r["D"].var(ddof=1) / n, r["P"].var(ddof=1) / n, var_saving(n, mu) / n, r["Pm"].var(ddof=1) / n),
              flush=True)
        assert np.all(r["D"] <= r["S"] + 1e-6) and np.all(r["T"] <= r["D"] + 1e-6)
    thr = thresholds(mu)
    print("realisation", fig_realisation())
    print("price", fig_price(mu, thr))
    fig_mean(res, mu)
    print("variance", fig_variance(res, mu))
    print("remainder", fig_remainder(res, mu))
    print("scatter", fig_scatter(res))
    print("blocks", fig_blocks(res, mu))
    print("hist", fig_hist(res))
    print("lengths", fig_lengths(res, mu))
    print("threshold", fig_threshold(thr, mu))
    print("confined", fig_confined(res))
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
