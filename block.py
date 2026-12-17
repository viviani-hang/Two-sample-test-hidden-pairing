"""Block scores, Split, binary comparators and the ordering checks in S8.17."""

from functools import lru_cache
import itertools
import transport as tr
import numpy as np
from scipy.stats import norm, chi, beta
from scipy.integrate import quad
from scipy.optimize import brentq
from math import sqrt, floor
from scipy.stats import binom

ALPHA = 0.05
Z = norm.isf(ALPHA)


def blocks(n, b):
    sizes = np.full(b, n // b, dtype=int)
    sizes[: n % b] += 1
    return sizes, np.r_[0, np.cumsum(sizes)]


@lru_cache(None)
def adjusted_cutoff(b, d):
    a = 1 / np.sqrt(2 * b * (2 * b - 1))
    s = np.sqrt(2 * (b - 1) / (2 * b - 1))

    def cdf(t):
        return quad(lambda x: norm.cdf((t + a * x) / s) * chi.pdf(x, d), 0, np.inf, epsabs=1e-10)[0]

    return brentq(lambda t: cdf(t) - 0.95, -2, 4)


def safe_ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(np.asarray(a, dtype=float)), where=np.asarray(b) > 0)


def block_pair_scores(values, n):
    """Block and Block-SV for block contrasts along the last axis."""
    values = np.asarray(values, dtype=float)
    b = values.shape[-1]
    if b < 2:
        raise ValueError("At least two blocks are required.")
    kappa2 = 2 - b * b / n
    if kappa2 <= 0:
        raise ValueError("Block requires kappa squared to be positive.")
    mbar = n / b
    const = np.all(values == values[..., :1], axis=-1)
    mean = np.where(const, values[..., 0], values.mean(axis=-1))
    sample_var = np.where(const, 0.0, values.var(axis=-1, ddof=1))
    mean_square = np.mean(values**2, axis=-1)
    variance = ((mbar - b + 1) * sample_var + (mbar - 1) * mean_square) / n
    block = safe_ratio(np.sqrt(kappa2) * mean, np.sqrt(np.maximum(variance, 0)))
    sv = safe_ratio(np.sqrt(b) * mean, np.sqrt(sample_var))
    sv = np.where((sample_var == 0) & (mean != 0), np.copysign(np.inf, mean), sv)
    return block, sv


def binary_v(k, m):
    q = k * (m - k)
    return (8 * q - 8 * m * q / (m - 2) + 16 * q * q / ((m - 1) * (m - 2))) / (m * (m - 3))


def binary_scores(x, y, overlap, sizes):
    n = sizes.sum()
    b = len(sizes)
    sx = 2 * x - sizes
    sy = 2 * y - sizes
    diff = sx - sy
    diff2 = 4 * (x + y - 2 * overlap)
    db = (diff**2 - diff2) / (sizes * (sizes - 1))
    block, ordinary = block_pair_scores(db, n)
    xsum = x.sum(axis=1)
    ysum = y.sum(axis=1)
    tx = 2 * xsum - n
    ty = 2 * ysum - n
    offx = (sx * sx - sizes) / (sizes * (sizes - 1))
    offy = (sy * sy - sizes) / (sizes * (sizes - 1))
    Sx = (offx + (ty[:, None] ** 2 - n) / (n * (n - 1)) - 2 * sx / sizes * ty[:, None] / n).sum(
        axis=1
    )
    Sy = (offy + (tx[:, None] ** 2 - n) / (n * (n - 1)) - 2 * sy / sizes * tx[:, None] / n).sum(
        axis=1
    )
    varx = binary_v(x, sizes).mean(axis=1) + binary_v(ysum, n)
    vary = binary_v(y, sizes).mean(axis=1) + binary_v(xsum, n)
    C = (1 / (sizes * (sizes - 1))).sum() + 2 / n * (1 / sizes).sum() + b * b / (n * (n - 1))
    split = (
        safe_ratio(Sx, np.sqrt(np.maximum(C * varx, 0)))
        + safe_ratio(Sy, np.sqrt(np.maximum(C * vary, 0)))
    ) / np.sqrt(2 + 8 / b)
    split = np.where((varx > 0) & (vary > 0), split, 0)
    dn = (tx - ty) / np.sqrt(n)
    return {
        "Block": block,
        "Block-adj": block,
        "Block-SV": ordinary,
        "Split": split,
        "Full-LF": np.abs(dn),
        "Full-Hoeffding": np.abs(dn),
        "ED-ind": dn * dn / 2,
    }


def summarize(scores, cuts, meta):
    rows = []
    for method, values in scores.items():
        count = int(np.sum(values > cuts[method]))
        n = len(values)
        lo = 0 if count == 0 else beta.ppf(0.025, count, n - count + 1)
        hi = 1 if count == n else beta.ppf(0.975, count + 1, n - count)
        rows.append(
            dict(
                **meta,
                method=method,
                reps=n,
                rejects=count,
                rate=count / n,
                lo=lo,
                hi=hi,
                cutoff=cuts[method]
            )
        )
    return rows


def dv(d):
    n = len(d)
    rows = d.sum(axis=1)
    total = rows.sum()
    return max(
        0.0,
        ((d * d).sum() - 2 * rows.dot(rows) / (n - 2) + total * total / ((n - 1) * (n - 2)))
        / (n * (n - 3)),
    )


def dense_scores(dx, dy, dxy, b):
    n = len(dx)
    sizes, edges = blocks(n, b)
    db = []
    ux = []
    uy = []
    vx = []
    vy = []
    xx = dx.sum() / (n * (n - 1))
    yy = dy.sum() / (n * (n - 1))
    for start, stop, m in zip(edges[:-1], edges[1:], sizes):
        ix = slice(start, stop)
        a = dx[ix, ix]
        c = dy[ix, ix]
        cr = dxy[ix, ix]
        av = a.sum() / (m * (m - 1))
        cv = c.sum() / (m * (m - 1))
        db.append(2 * (cr.sum() - np.trace(cr)) / (m * (m - 1)) - av - cv)
        ux.append(2 * dxy[ix, :].sum() / (m * n) - av - yy)
        uy.append(2 * dxy[:, ix].sum() / (m * n) - cv - xx)
        vx.append(dv(a))
        vy.append(dv(c))
    block, ordinary = map(float, block_pair_scores(db, n))
    C = (1 / (sizes * (sizes - 1))).sum() + 2 / n * (1 / sizes).sum() + b * b / (n * (n - 1))
    vX = np.mean(vx) + dv(dy)
    vY = np.mean(vy) + dv(dx)
    split = (
        (sum(ux) / np.sqrt(C * vX) + sum(uy) / np.sqrt(C * vY)) / np.sqrt(2 + 8 / b)
        if min(vX, vY) > 0
        else 0.0
    )
    return {"Block": block, "Block-adj": block, "Block-SV": ordinary, "Split": split}


def ordered_scores(dx, dy, dxy, b, px, py, constants):
    n = len(dx)
    sizes, edges = blocks(n, b)
    xx, yy, fullvx, fullvy, rowcross, colcross, _ = constants
    db = []
    ux = []
    uy = []
    vx = []
    vy = []
    for a, e, m in zip(edges[:-1], edges[1:], sizes):
        ix = px[a:e]
        iy = py[a:e]
        da = dx[np.ix_(ix, ix)]
        dc = dy[np.ix_(iy, iy)]
        cross = dxy[np.ix_(ix, iy)]
        av = da.sum() / (m * (m - 1))
        cv = dc.sum() / (m * (m - 1))
        db.append(2 * (cross.sum() - np.trace(cross)) / (m * (m - 1)) - av - cv)
        ux.append(2 * rowcross[ix].sum() / (m * n) - av - yy)
        uy.append(2 * colcross[iy].sum() / (m * n) - cv - xx)
        vx.append(dv(da))
        vy.append(dv(dc))
    block, ordinary = map(float, block_pair_scores(db, n))
    C = (1 / (sizes * (sizes - 1))).sum() + 2 / n * (1 / sizes).sum() + b * b / (n * (n - 1))
    varx = np.mean(vx) + fullvy
    vary = np.mean(vy) + fullvx
    split = (
        (sum(ux) / np.sqrt(C * varx) + sum(uy) / np.sqrt(C * vary)) / np.sqrt(2 + 8 / b)
        if min(varx, vary) > 0
        else 0
    )
    return {"Block": block, "Block-adj": block, "Block-SV": ordinary, "Split": split}


def verify():
    rng = np.random.default_rng(17181)
    checks = []
    for n, b in [(29, 5), (40, 5), (61, 7)]:
        sizes, edges = blocks(n, b)
        for _ in range(8):
            x = rng.choice([-1.0, 1.0], n)
            y = rng.choice([-1.0, 1.0], n)
            xc = []
            yc = []
            oc = []
            for s, e in zip(edges[:-1], edges[1:]):
                xc.append(np.sum(x[s:e] > 0))
                yc.append(np.sum(y[s:e] > 0))
                oc.append(np.sum((x[s:e] > 0) & (y[s:e] > 0)))
            fast = binary_scores(np.array([xc]), np.array([yc]), np.array([oc]), sizes)
            dense = dense_scores(abs(x[:, None] - x), abs(y[:, None] - y), abs(x[:, None] - y), b)
            for method in dense:
                assert np.allclose(fast[method][0], dense[method], rtol=1e-10, atol=1e-10), (
                    method,
                    fast[method],
                    dense[method],
                )
            checks.append(
                dict(n=n, b=b, max_abs_error=max(abs(fast[k][0] - dense[k]) for k in dense))
            )
    # Exhaustive all-reordering identity on a genuinely dependent small cohort.
    x = np.array([-0.2, 0.7, 1.9, 3.0])
    y = np.array([0.1, 1.1, 1.3, 2.6])
    vals = []
    for p in itertools.permutations(range(4)):
        for q in itertools.permutations(range(4)):
            xx = x[list(p)]
            yy = y[list(q)]
            z = xx - yy
            vals.append(np.mean([z[0] * z[1], z[2] * z[3]]))
    target = (
        (x.sum() ** 2 - (x * x).sum()) + (y.sum() ** 2 - (y * y).sum())
    ) / 12 - 2 * x.mean() * y.mean()
    assert abs(np.mean(vals) - target) < 1e-12
    # Positive transportation-polytope example at every corner.
    A = np.array(
        [[(1 + np.sqrt(3)) / 6, (1 - np.sqrt(3)) / 6], [(1 - np.sqrt(3)) / 6, (1 + np.sqrt(3)) / 6]]
    )
    entries = []
    for rho1 in [-0.25, 0.5]:
        for rho2 in [-0.25, 0.5]:
            C = A @ np.diag([rho1, rho2]) @ A
            L = np.block(
                [[C, -C.sum(axis=1)[:, None]], [-C.sum(axis=0)[None, :], np.array([[C.sum()]])]]
            )
            J = np.ones((3, 3)) / 9 + L
            assert (
                J.min() > 0
                and np.allclose(J.sum(axis=0), 1 / 3)
                and np.allclose(J.sum(axis=1), 1 / 3)
            )
            entries.append(float(J.min()))

    return dict(
        count_checks=len(checks),
        max_error=max(c["max_abs_error"] for c in checks),
        orderings=len(vals),
        reordering_error=abs(np.mean(vals) - target),
        minimum_corner_cell=min(entries),
    )


def observed_scores(x, y, kernel):
    n = len(x)
    s = len(kernel)
    b = max(2, int(np.floor(n ** (1 / 3) + 1e-12)))
    _, edges = blocks(n, b)
    differences = []
    kernel_diagonal = np.diag(kernel)
    for lo, hi in zip(edges[:-1], edges[1:]):
        d = np.bincount(x[lo:hi], minlength=s) - np.bincount(y[lo:hi], minlength=s)
        paired_diagonal = np.sum(
            kernel_diagonal[x[lo:hi]] + kernel_diagonal[y[lo:hi]] - 2 * kernel[x[lo:hi], y[lo:hi]]
        )
        differences.append((d @ kernel @ d - paired_diagonal) / ((hi - lo) * (hi - lo - 1)))
    block, ordinary = block_pair_scores(differences, n)
    return {
        "Block": float(block),
        "Block-SV": float(ordinary),
        "full_statistic": tr.full_statistic(x, y, kernel),
        "B": b,
    }


def growth_variance(k, m):
    k = np.asarray(k, dtype=float)
    m = np.asarray(m, dtype=float)
    # 16 k(m-k)(k-1)(m-k-1)/(m)_4, with all factors scaled before products.
    return 16 * (k / m) * ((m - k) / (m - 1)) * ((k - 1) / (m - 2)) * ((m - k - 1) / (m - 3))


def ratio(x, y):
    return np.divide(x, y, out=np.zeros_like(x, dtype=float), where=y > 0)


def growth_scores(x, y, o, s):
    s = np.asarray(s, dtype=float)
    n = float(s.sum())
    b = len(s)
    d = np.asarray(x - y, dtype=float)
    w = x + y - 2 * o
    db = 4 * (d * d - w) / (s * (s - 1))
    const = np.all(db == db[:, :1], axis=1)
    M = np.where(const, db[:, 0], db.mean(1))
    v = np.where(const, 0.0, db.var(1, ddof=1))
    tot = d.sum(1)
    kappa2 = 2 - b * b / n
    if kappa2 <= 0:
        raise ValueError("Block requires kappa squared to be positive.")
    V = ((n / b - b + 1) * v + (n / b - 1) * np.mean(db**2, axis=1)) / n
    bl = ratio(sqrt(kappa2) * M, np.sqrt(np.maximum(V, 0)))
    sv = ratio(sqrt(b) * M, np.sqrt(v))
    sv = np.where((v == 0) & (M > 0), np.inf, sv)
    sv = np.where((v == 0) & (M < 0), -np.inf, sv)
    sx = 2 * x - s
    sy = 2 * y - s
    tx = sx.sum(1)
    ty = sy.sum(1)
    ax = (
        ((sx * sx - s) / (s * (s - 1))).sum(1)
        + b * (ty * ty - n) / (n * (n - 1))
        - 2 * (sx / s).sum(1) * (ty / n)
    )
    ay = (
        ((sy * sy - s) / (s * (s - 1))).sum(1)
        + b * (tx * tx - n) / (n * (n - 1))
        - 2 * (sy / s).sum(1) * (tx / n)
    )
    vx = growth_variance(x, s).mean(1) + growth_variance(y.sum(1), n)
    vy = growth_variance(y, s).mean(1) + growth_variance(x.sum(1), n)
    C = (1 / (s * (s - 1))).sum() + 2 / n * (1 / s).sum() + b * b / (n * (n - 1))
    sp = (
        ratio(ax, np.sqrt(C * np.maximum(0, vx))) + ratio(ay, np.sqrt(C * np.maximum(0, vy)))
    ) / sqrt(2 + 8 / b)
    sp = np.where((vx > 0) & (vy > 0), sp, 0.0)
    return np.column_stack((bl, sv, sp, 2 * abs(tot) / sqrt(n)))


def cp(k, m, alpha=0.05):
    return (
        0.0 if not k else beta.ppf(alpha / 2, k, m - k + 1),
        1.0 if k == m else beta.isf(alpha / 2, k + 1, m - k),
    )


def bandwidth_scores(x, y, normals2):
    """Return decisions with kernels in rows and the four reported methods in columns."""
    n = len(x)
    b = int(np.cbrt(n))
    sizes, edges = blocks(n, b)
    points, indices, counts = np.unique(np.r_[x, y], return_inverse=True, return_counts=True)
    ix, iy = indices[:n], indices[n:]
    groups = np.repeat(np.arange(b), sizes)
    diff = np.zeros((len(points), b))
    np.add.at(diff, (ix, groups), 1)
    np.add.at(diff, (iy, groups), -1)
    d = diff.sum(axis=1)
    distance = np.abs(points[:, None] - points[None, :])
    decisions = []
    for ell in (None, 12.5, 25.0, 50.0):
        if ell is None:
            a = points - points[0]
            K = (a[:, None] + a[None, :] - distance) / 2
            cost = distance
            med = points[np.searchsorted(np.cumsum(counts), n)]
            tau = np.dot(counts, np.abs(points - med)) / n
            quad = np.diff(points) @ (d.cumsum()[:-1] ** 2)
        else:
            exp_arg = -(distance**2) / (2 * ell**2)
            K = np.exp(exp_arg)
            cost = -2 * np.expm1(exp_arg)
            tau = tr.bandwidth_budget(cost, counts)
            quad = d @ K @ d
        diag = np.add.reduceat(cost[ix, iy], edges[:-1])
        contrasts = (np.sum(diff * (K @ diff), axis=0) - diag) / (sizes * (sizes - 1))
        block, sv = block_pair_scores(contrasts, n)
        cs, ct = tr.bandwidth_cutoffs(K, counts, tau, normals2)
        decisions.append((block > Z, sv > Z, quad / n > cs, quad / n > ct))
    return decisions


def growth_limit(theta, p, h, cuts, level):
    """Null, root and block path limits for the growing binary design."""
    sd = sqrt(2 * (1 - theta))
    cl = cuts[3]
    if p == 0:
        return [level] * 3 + [2 * norm.sf(cl / sd)]
    if p == 1:
        return [level] * 3 + [norm.sf((cl - h) / sd) + norm.cdf((-cl - h) / sd)]
    return [norm.sf(cuts[0] - h * h / sqrt(8))] * 2 + [norm.sf(cuts[2] - h * h), 1.0]


def direct_full(n, m, critical):
    # Condition on M, the number of discordant latent signs. Then D=2K-M
    # where K counts (+,-) discordances, and the score is 2|D|/sqrt(N).
    q = m[0, 1] + m[1, 0]
    p = m[0, 1] / q
    d = floor(critical * sqrt(n) / 2) + 1
    l = int(binom.ppf(1e-13, n, q))
    u = int(binom.isf(1e-13, n, q))
    j = np.arange(l, u + 1, dtype=int)
    prob = binom.sf((j + d + 1) // 2 - 1, j, p) + binom.cdf((j - d) // 2, j, p)
    return float(np.dot(binom.pmf(j, n, q), prob)), float(
        binom.cdf(l - 1, n, q) + binom.sf(u, n, q)
    )
