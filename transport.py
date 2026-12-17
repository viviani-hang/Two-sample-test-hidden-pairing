"""Full-sample kernel calibration with an integer-checked transport dual.

The transport certificate concerns the supplied empirical cost matrix.
The Gaussian calibration has an asymptotic, not finite-sample, guarantee.
"""

from fractions import Fraction
import math
import numpy as np

from scipy.optimize import linprog, root
from scipy.stats import norm
from functools import lru_cache
from scipy.sparse import coo_matrix
from scipy.linalg import eigh


ALPHA = 0.05
SCALE = 2**36
_constraints = {}


def _counts(values, name):
    raw = np.asarray(values)
    if raw.ndim != 1 or not len(raw):
        raise ValueError(f"{name} must be a nonempty vector of positive integers.")
    integers = []
    for value in raw:
        n = int(value)
        if n != value or n <= 0:
            raise ValueError(f"{name} must contain positive integer counts.")
        integers.append(n)
    # The floating-point LP must represent each margin, including doubled
    # margins in the symmetric formulation, exactly. Certification below
    # nevertheless uses Python integers for every sum and comparison.
    if sum(integers) > 2**52:
        raise ValueError("Total count exceeds the exact binary64 solver range.")
    return np.asarray(integers, dtype=np.int64)


def _solver_cost(cost):
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 2 or not cost.size or not np.isfinite(cost).all():
        raise ValueError("The cost must be a nonempty finite matrix.")
    magnitude = float(np.max(np.abs(cost)))
    exponent = math.frexp(magnitude)[1] - 1 if magnitude and not 0.5 <= magnitude <= 2 else 0
    return cost, np.ldexp(cost, -exponent), exponent


def _dyadic_integer(value, exponent, upward):
    """Round the exact stored binary64 value times 2**exponent."""
    numerator, denominator = float(value).as_integer_ratio()
    if exponent >= 0:
        numerator <<= exponent
    else:
        denominator <<= -exponent
    return -((-numerator) // denominator) if upward else numerator // denominator


def _cost_integers(cost, exponent, upward):
    return np.asarray(
        [_dyadic_integer(x, 36 - exponent, upward) for x in cost.ravel()], dtype=object
    ).reshape(cost.shape)


def _rounded_flow(values, left, right):
    raw = np.asarray(values, dtype=float)
    if not np.isfinite(raw).all():
        raise ArithmeticError("The solver returned nonfinite flow values.")
    flow = np.asarray([int(round(float(x))) for x in raw.ravel()], dtype=object).reshape(raw.shape)
    if any(x < 0 for x in flow.ravel()):
        raise ArithmeticError("The rounded transport plan has negative mass.")
    if [sum(row) for row in flow] != [int(x) for x in left] or [
        sum(flow[:, j]) for j in range(flow.shape[1])
    ] != [int(x) for x in right]:
        raise ArithmeticError("Rounded transport plan is not exactly feasible.")
    return np.asarray(flow, dtype=np.int64)


def _endpoints(lower_num, lower_den, upper_num, upper_den, exponent):
    factor = Fraction(2**exponent) if exponent >= 0 else Fraction(1, 2 ** (-exponent))
    lo = Fraction(lower_num, lower_den) * factor
    hi = Fraction(upper_num, upper_den) * factor
    if lo > hi:
        raise ArithmeticError("The primal certificate exceeds the dual certificate.")
    try:
        lower = float(np.nextafter(float(lo), -np.inf))
        upper = float(np.nextafter(float(hi), np.inf))
    except OverflowError as exc:
        raise ArithmeticError("Certificate endpoints exceed the binary64 output range.") from exc
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ArithmeticError("Certificate endpoints exceed the binary64 output range.")
    if Fraction.from_float(lower) > lo or Fraction.from_float(upper) < hi:
        raise ArithmeticError("Certificate endpoints were not rounded outward.")
    return lower, upper


@lru_cache(maxsize=6)
def _design(r):
    i, j = np.triu_indices(r)
    rows = np.arange(len(i))
    a = coo_matrix(
        (-np.ones(2 * len(i)), (np.r_[rows, rows], np.r_[i, j])), shape=(len(i), r)
    ).tocsr()
    return i, j, a


def symmetric_transport(cost, counts, return_plan=False):
    counts = _counts(counts, "counts")
    r = len(counts)
    total = sum(map(int, counts))
    cost, solver_cost, exponent = _solver_cost(cost)
    if cost.shape != (r, r) or not np.array_equal(cost, cost.T):
        raise ValueError("Symmetric transport requires an exactly symmetric cost matrix.")
    i, j, a = _design(r)
    opt = linprog(
        2 * counts,
        A_ub=a,
        b_ub=-solver_cost[i, j],
        bounds=(None, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    mass = np.asarray([int(round(float(x))) for x in -opt.ineqlin.marginals], dtype=object)
    flow2 = np.zeros((r, r), dtype=object)
    np.add.at(flow2, (i, j), mass)
    np.add.at(flow2, (j, i), mass)
    flow2 = _rounded_flow(flow2, 2 * counts, 2 * counts)
    pot = np.asarray([_dyadic_integer(x, 36, True) for x in opt.x], dtype=object)
    upper_cost = _cost_integers(cost, exponent, True)
    lower_cost = _cost_integers(cost, exponent, False)
    violation = max(0, int(np.max(upper_cost - pot[:, None] - pot[None, :])))
    pot = pot + (violation + 1) // 2
    if not np.all(pot[:, None] + pot[None, :] >= upper_cost):
        raise ArithmeticError("The transport dual is not exactly feasible.")
    upper_num = 2 * sum(int(x) * int(y) for x, y in zip(pot, counts))
    lower_num = sum(int(x) * int(y) for x, y in zip(flow2.ravel(), lower_cost.ravel()))
    lower, upper = _endpoints(lower_num, 2 * total * SCALE, upper_num, total * SCALE, exponent)
    if np.all(cost >= 0) and upper < 0:
        raise ArithmeticError("A nonnegative cost cannot have a negative upper certificate.")
    out = {
        "upper": upper,
        "lower": lower,
        "gap": upper - lower,
        "support_left": r,
        "support_right": r,
        "dual_violation_units_before_repair": violation,
        "dyadic_scale": SCALE,
        "cost_scale_exponent": exponent,
        "integer_arithmetic": "Python arbitrary precision",
        "exact_margin_check": True,
        "exact_dual_check": True,
    }
    if return_plan:
        out.update(flow2=flow2, dual=pot)
    return out


def constraints(r, s):
    key = (r, s)
    if key not in _constraints:
        j = np.arange(r * s)
        _constraints[key] = coo_matrix(
            (
                np.ones(2 * r * s),
                (np.r_[np.repeat(np.arange(r), s), r + np.tile(np.arange(s), r)], np.r_[j, j]),
            ),
            shape=(r + s, r * s),
        ).tocsr()
    return _constraints[key]


def transport(cost, left, right=None, return_plan=False):
    """Maximize expected cost over integer-margin transportation tables.

    A rounded feasible primal and an integer-checked feasible dual give bounds
    on the exact LP for the stored binary64 cost matrix. No quantile optimality
    is implied. The dyadic rounding error is recorded in the gap.
    """
    left = _counts(left, "left")
    right = left if right is None else _counts(right, "right")
    total = sum(map(int, left))
    cost, solver_cost, exponent = _solver_cost(cost)
    r, s = cost.shape
    if total != sum(map(int, right)) or (r, s) != (len(left), len(right)):
        raise ValueError("Cost dimensions and equal total margins are required.")
    opt = linprog(
        -solver_cost.ravel(),
        A_eq=constraints(r, s),
        b_eq=np.r_[left, right],
        bounds=(0, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    flow = _rounded_flow(opt.x.reshape(r, s), left, right)
    dual = -opt.eqlin.marginals
    a = np.asarray([_dyadic_integer(x, 36, True) for x in dual[:r]], dtype=object)
    b = np.asarray([_dyadic_integer(x, 36, True) for x in dual[r:]], dtype=object)
    upper_cost = _cost_integers(cost, exponent, True)
    lower_cost = _cost_integers(cost, exponent, False)
    violation = max(0, int(np.max(upper_cost - a[:, None] - b[None, :])))
    a = a + violation
    if not np.all(a[:, None] + b[None, :] >= upper_cost):
        raise ArithmeticError("The transport dual is not exactly feasible.")
    numerator = sum(int(x) * int(y) for x, y in zip(a, left)) + sum(
        int(x) * int(y) for x, y in zip(b, right)
    )
    lower_num = sum(int(x) * int(y) for x, y in zip(flow.ravel(), lower_cost.ravel()))
    denominator = total * SCALE
    lower, upper = _endpoints(lower_num, denominator, numerator, denominator, exponent)
    if np.all(cost >= 0) and upper < 0:
        raise ArithmeticError("A nonnegative cost cannot have a negative upper certificate.")
    result = {
        "upper": upper,
        "lower": lower,
        "gap": upper - lower,
        "support_left": r,
        "support_right": s,
        "dual_violation_units_before_repair": violation,
        "dyadic_scale": SCALE,
        "cost_scale_exponent": exponent,
        "integer_arithmetic": "Python arbitrary precision",
        "exact_margin_check": True,
        "exact_dual_check": True,
    }
    if return_plan:
        result.update(flow=flow, dual_left=a, dual_right=b)
    return result


def fill_spectrum(bounds, tau):
    bounds = np.sort(np.maximum(bounds, 0))[::-1]
    return np.minimum(bounds, np.maximum(0, tau - np.r_[0, np.cumsum(bounds[:-1])]))


def full_thresholds(
    kernel,
    counts,
    alpha=ALPHA,
    certificate=False,
    rng=None,
    reference_draws=399,
    diameter_squared=2.0,
):
    """The caller supplies a global squared feature-diameter bound.

    The default 2 is for the normalized Gaussian kernel used in this study.
    """
    counts = _counts(counts, "counts")
    kernel = np.asarray(kernel, dtype=float)
    if kernel.shape != (len(counts), len(counts)) or not np.isfinite(kernel).all():
        raise ValueError("The kernel must be a finite square matrix matching the counts.")
    if not np.array_equal(kernel, kernel.T):
        raise ValueError("The kernel matrix must be symmetric.")
    if not np.isfinite(diameter_squared) or diameter_squared < 0:
        raise ValueError("The feature-diameter bound must be finite and nonnegative.")
    if not 0 < alpha < 1 or reference_draws < 1 or int(reference_draws) != reference_draws:
        raise ValueError("Use 0<alpha<1 and a positive integer reference_draws.")
    p = counts / counts.sum()
    mean = kernel @ p
    centered = kernel - mean[:, None] - mean[None, :] + p @ mean
    w = np.sqrt(p)
    gram = w[:, None] * centered * w[None, :]
    spectrum = np.maximum(eigh(gram, eigvals_only=True, check_finite=False), 0)[::-1]
    lam = float(spectrum[0])
    trace = float(np.dot(p, np.diag(kernel)) - p @ mean)
    cost = np.diag(kernel)[:, None] + np.diag(kernel)[None, :] - 2 * kernel
    cert = symmetric_transport(cost, counts) if certificate else simulation_budget(cost, counts)
    if cert["upper"] < 0:
        raise ArithmeticError("A squared feature-distance budget cannot be negative.")
    bounds = 4 * spectrum
    if cost.max() > diameter_squared + 1e-10:
        raise ValueError("The supplied feature-diameter bound fails on the observed support.")
    tau = min(cert["upper"], float(bounds.sum()), diameter_squared)
    if rng is None:
        rng = np.random.default_rng(2026111502)
    filled = fill_spectrum(bounds, tau)
    chi = rng.standard_normal((reference_draws, len(p))) ** 2
    spectral = chi @ bounds
    filled_draws = chi @ filled
    # The hybrid reference stochastically dominates every Gaussian null law.
    hybrid = np.minimum(spectral, np.maximum(2 * tau, filled_draws))
    rank = int(np.ceil((reference_draws + 1) * (1 - alpha))) - 1
    if rank >= reference_draws:
        raise ValueError("Too few reference draws for the requested level.")
    spectral_cut = float(np.partition(spectral, rank)[rank])
    hybrid_cut = float(np.partition(hybrid, rank)[rank])
    assert hybrid_cut <= spectral_cut + 1e-12
    out = {
        "Full-Transport": hybrid_cut,
        "Full-Spectral": spectral_cut,
        "Full-Strict": diameter_squared * (1 + np.sqrt(2 * np.log(1 / alpha))) ** 2,
        "trace": trace,
        "largest_eigenvalue": lam,
        "transport_trace": tau,
        "transport_gap": cert["gap"],
        "reference_draws": reference_draws,
    }
    if certificate:
        out["certificate"] = cert
        out["spectral_bounds"] = bounds
    return out


def simulation_budget(cost, counts):
    # Identical dual LP with bounded int64 arithmetic for the small pooled samples.
    # Scale by a power of two before rounding. Check margins and dual feasibility.
    r = len(counts)
    total = int(counts.sum())
    if total > 10000 or r > 1000:
        return symmetric_transport(cost, counts)
    i, j, a = _design(r)
    _, c, exponent = _solver_cost(cost)
    opt = linprog(
        2 * counts,
        A_ub=a,
        b_ub=-c[i, j],
        bounds=(None, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    if np.max(np.abs(opt.x)) > 16 or np.max(np.abs(opt.ineqlin.marginals)) > 2 * total + 1:
        return symmetric_transport(cost, counts)
    mass = np.rint(-opt.ineqlin.marginals).astype(np.int64)
    margins = np.bincount(i, mass, minlength=r) + np.bincount(j, mass, minlength=r)
    if mass.min() < 0 or not np.array_equal(margins, 2 * counts):
        raise ArithmeticError("Invalid simulation transport plan")
    pot = np.ceil(opt.x * SCALE).astype(np.int64)
    up = np.ceil(c[i, j] * SCALE).astype(np.int64)
    pot += (max(0, int(np.max(up - pot[i] - pot[j]))) + 1) // 2
    if np.any(pot[i] + pot[j] < up):
        raise ArithmeticError("Invalid dual")
    lower_num = int(mass @ np.floor(c[i, j] * SCALE).astype(np.int64))
    upper_num = 2 * int(pot @ counts)
    lower, upper = _endpoints(lower_num, total * SCALE, upper_num, total * SCALE, exponent)
    return {"upper": upper, "lower": lower, "gap": upper - lower}


def gaussian_bracket(bounds, tau_upper, tau_lower=None, alpha=0.05):
    """Gaussian calibration bracket for given population spectral/trace bounds.

    Numerical calls are evaluations of the mathematical formula, not rigorous
    interval certification of the eigenvalues or transcendental functions.
    """
    if tau_lower is None:
        tau_lower = tau_upper
    if not 0 < alpha < 1 or not 0 <= tau_lower <= tau_upper:
        raise ValueError("Invalid trace interval or level.")
    bounds = np.sort(np.asarray(bounds, dtype=float))[::-1]
    if np.any(bounds < 0) or tau_upper > bounds.sum() + 1e-10:
        raise ValueError("Invalid spectral budget.")
    if tau_upper == 0:
        return {"lower": 0.0, "upper": 0.0, "second_moment": 0.0, "largest_fill": 0.0}
    g = fill_spectrum(bounds, tau_upper)
    v = float(g @ g)
    r = float(g.max())
    t = np.log(1 / alpha)
    return {
        "lower": max(0.0, tau_lower - np.sqrt(2 * v * alpha / (1 - alpha))),
        "upper": float(tau_upper + 2 * np.sqrt(v * t) + 2 * r * t),
        "second_moment": v,
        "largest_fill": r,
    }


def construct_models(model):
    values, x, y, K = model
    s = len(values)
    p = np.bincount(x, minlength=s) / len(x)
    q = np.bincount(y, minlength=s) / len(y)
    pooled = (p + q) / 2
    h = (q - p) / (2 * pooled)
    z = (values - pooled @ values) / np.sqrt(pooled @ (values - pooled @ values) ** 2)
    A = np.c_[np.ones(s), z]
    residual = lambda ab: A.T @ (pooled * np.clip(h - A @ ab, -1, 1))
    fit = root(residual, [0.0, pooled @ (h * z)])
    if not fit.success or np.max(np.abs(residual(fit.x))) > 1e-11:
        raise ArithmeticError("Equal-mean score projection failed its moment constraints.")
    shape = np.clip(h - A @ fit.x, -1, 1)
    d = q - p
    ds = 2 * pooled * shape
    original_mmd = np.sqrt(d @ K @ d)
    target = 0.5 * original_mmd
    unscaled_shape = np.sqrt(ds @ K @ ds)
    shape_scale = target / unscaled_shape
    if not 0 < shape_scale < 1:
        raise ArithmeticError("Requested fixed MMD is infeasible for shape direction.")
    scores = np.stack([0.5 * h, shape_scale * shape])
    left = pooled[None, :] * (1 - scores)
    right = pooled[None, :] * (1 + scores)
    plans = []
    cost = 2 - 2 * K
    feasibility = []
    for a, b in zip(left, right):
        opt = linprog(
            -cost.ravel(),
            A_eq=constraints(s, s),
            b_eq=np.r_[a, b],
            bounds=(0, None),
            method="highs",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if not opt.success:
            raise RuntimeError(opt.message)
        G = np.maximum(opt.x.reshape(s, s), 0)
        err = max(np.max(np.abs(G.sum(1) - a)), np.max(np.abs(G.sum(0) - b)))
        if err > 1e-10:
            raise ArithmeticError("Population transport margin mismatch.")
        plans.append(G)
        feasibility.append(float(err))
    return {
        "values": values,
        "kernel": K,
        "pooled": pooled,
        "left": left,
        "right": right,
        "plans": np.stack(plans),
        "original_mmd": float(original_mmd),
        "unscaled_shape": float(unscaled_shape),
        "shape_scale": float(shape_scale),
        "shape_projection_multipliers": fit.x,
        "population_plan_margin_error": np.array(feasibility),
    }


def glucose_contrasts(model, cases):
    """Section S8.5. Check the two final contrasts against the common target."""
    rows = []
    for j, case in enumerate(cases):
        d = model["right"][j] - model["left"][j]
        gap = float(d @ model["values"])
        mmd = float(np.sqrt(d @ model["kernel"] @ d))
        if abs(mmd - model["original_mmd"] / 2) > 1e-12 or (j == 1 and abs(gap) > 1e-12):
            raise ArithmeticError(f"Invalid glucose contrast for {case}.")
        rows.append(
            dict(
                case=case,
                original_mmd=model["original_mmd"],
                unscaled_mmd=model["unscaled_shape"] if j else model["original_mmd"],
                scale=model["shape_scale"] if j else 0.5,
                final_mmd=mmd,
                mean_difference_mg_dL=gap,
                max_margin_error=model["population_plan_margin_error"][j],
            )
        )
    return pd.DataFrame(rows)


def scalar_scores(x, y, values):
    n = len(x)
    s = len(values)
    d = np.bincount(y, minlength=s) - np.bincount(x, minlength=s)
    ks = np.max(np.abs(np.cumsum(d))) / n
    band = 2 * np.sqrt(np.log(4 / ALPHA) / (2 * n))
    a = values[x]
    b = values[y]
    sd = np.std(np.r_[a, b], ddof=1)
    score = (
        np.sqrt(n) * abs(a.mean() - b.mean()) / (2 * sd * norm.isf(ALPHA / 2)) if sd > 0 else 0.0
    )
    return {"Full-DKW": float(ks / band), "Mean-Envelope": float(score)}


from fractions import Fraction as F
from math import comb, isqrt, log, sqrt

from scipy.optimize import brentq
from scipy.stats import chi2, gamma


def inverse_sqrt2_bounds(digits=35):
    scale = 10**digits
    integer = isqrt(scale * scale // 2)
    return F(integer, scale), F(integer + 1, scale)


def exp_minus_bounds(x, terms=120):
    """Alternating-series bounds; terms are decreasing beyond index 120."""
    assert x >= 0 and terms > x
    total, term = F(1), F(1)
    for n in range(1, terms + 1):
        term *= -x / n
        total += term
    next_total = total + term * (-x) / (terms + 1)
    return min(total, next_total), max(total, next_total)


def transport_survival_bounds(x, mixture_terms=70):
    lam = F(3, 4) * x
    square_lo, square_hi = inverse_sqrt2_bounds()
    exp_lo, exp_hi = exp_minus_bounds(lam)
    exp_sum, exp_term, mixture_sum = F(1), F(1), F(0)
    for j in range(mixture_terms):
        if j:
            exp_term *= lam / j
            exp_sum += exp_term
        mixture_sum += F(comb(2 * j, j), 8**j) * exp_sum
    first_omitted = F(comb(2 * mixture_terms, mixture_terms), 8**mixture_terms)
    lower = square_lo * exp_lo * mixture_sum
    upper = square_hi * exp_hi * mixture_sum + 2 * square_hi * first_omitted
    assert lower <= upper
    return lower, upper


def survival_float(x):
    return sum(
        comb(2 * j, j) / (8**j * sqrt(2)) * gamma.sf(x, j + 1, scale=4 / 3) for j in range(100)
    )


def population_examples():
    certificate = []
    for numerator in [617104, 617105]:
        x = F(numerator, 100000)
        lo, hi = transport_survival_bounds(x)
        certificate.append(
            dict(
                x=str(x),
                lower=float(lo),
                upper=float(hi),
                tail_definitely_above_005=(lo > F(1, 20)),
                tail_definitely_below_005=(hi < F(1, 20)),
                rational_interval_width=float(hi - lo),
            )
        )
    assert certificate[0]["tail_definitely_above_005"]
    assert certificate[1]["tail_definitely_below_005"]
    cstar = -2 * log(0.05)
    ctransport = brentq(lambda x: survival_float(x) - 0.05, 5, 8, xtol=1e-13)
    cenvelope = 4 * cstar / 3
    result = dict(
        cstar=cstar,
        ctransport=ctransport,
        cenvelope=cenvelope,
        fraction_recovered=(cenvelope - ctransport) / (cenvelope - cstar),
        transposition_tail=chi2.sf(3 * cstar / 4, 1),
        rational_endpoint_checks=certificate,
        diffuse=[],
    )
    for s in [2, 20, 100, 1000, 10000]:
        feasible = 4 / s * chi2.ppf(0.95, s / 2)
        spectral = 4 / s * chi2.ppf(0.95, s - 1)
        hybrid = min(spectral, max(4, feasible))
        analytic = 2 + 2 * sqrt(8 * log(20) / s) + 8 * log(20) / s
        result["diffuse"].append(
            dict(
                categories=s, feasible=feasible, spectral=spectral, hybrid=hybrid, analytic=analytic
            )
        )

    return result


def _gaussian_cost_interval(t):
    if t >= 40:
        lower, upper = Fraction(0), Fraction(2, 5) ** 40
    else:
        term = upper = Fraction(1)
        for degree in range(1, 201):
            term *= -t / degree
            upper += term
        lower = upper - term * t / 201
    return 2 * (1 - upper), 2 * (1 - lower)


def _verify_nhanes_gaussian(cost, values, lower, upper):
    size = 239
    if values.shape != (size,) or cost.shape != (size, size) or not np.isfinite(values).all():
        raise ValueError("Expected the 239 finite NHANES support points and their costs.")
    points = [Fraction.from_float(float(value)) for value in values]
    error_ceiling = Fraction("2.42e-16")
    intervals = {}
    for i, x in enumerate(points):
        for j, y in enumerate(points):
            t = (x - y) ** 2 / 1250
            if t not in intervals:
                intervals[t] = _gaussian_cost_interval(t)
            lo, hi = intervals[t]
            stored = Fraction.from_float(float(cost[i, j]))
            if max(abs(stored - lo), abs(stored - hi)) >= error_ceiling:
                raise ArithmeticError(f"Exact Gaussian cost error bound fails at ({i}, {j}).")
    # A uniform cost bound also bounds the objective difference because the
    # plan has total probability mass one.
    # Round the verified endpoints outwards at the precision used in Section 7.
    scale = 10**12
    lo = math.floor((lower - error_ceiling) * scale)
    hi = math.ceil((upper + error_ceiling) * scale)
    return {
        "cost_entries": size * size,
        "absolute_cost_error_below": "2.42e-16",
        "tau_interval": (Fraction(lo, scale), Fraction(hi, scale)),
    }


def check_nhanes_costs(values, K, cert):
    cost = 2 - 2 * K
    lo, hi = map(Fraction.from_float, (cert["lower"], cert["upper"]))
    return _verify_nhanes_gaussian(cost, values, lo, hi)


def full_statistic(x, y, kernel):
    """N times the squared empirical kernel mean distance on a finite support."""
    diff = np.bincount(x, minlength=len(kernel)) - np.bincount(y, minlength=len(kernel))
    return float(diff @ kernel @ diff) / len(x)


# S8.16. The same normal draws are used for all four kernels in a cohort.
def bandwidth_cutoffs(K, counts, tau, normals2):
    """Project away sqrt(p) before taking the empirical eigenvalues."""
    p = counts / counts.sum()
    w = np.sqrt(p)
    gram = K * np.outer(w, w)
    w[0] += 1
    w /= np.linalg.norm(w)
    t = gram @ w
    H = gram - 2 * (np.outer(w, t) + np.outer(t, w)) + 4 * (w @ t) * np.outer(w, w)
    ev = eigh(H[1:, 1:], eigvals_only=True, check_finite=False)
    b = 4 * ev[ev > 0][::-1]
    tau = min(tau, b.sum())
    z = normals2[: len(b)]
    qb = b @ z
    qg = fill_spectrum(b, tau) @ z
    qt = np.minimum(qb, np.maximum(2 * tau, qg))
    return np.partition(qb, 949)[949], np.partition(qt, 949)[949]


def bandwidth_budget(cost, counts):
    """Dual upper bound for the outward-rounded Gaussian costs in S8.16."""
    # Costs lie between zero and two. Verify the rounded dual with
    # integers before dividing by the total mass.
    r = len(counts)
    i, j, A = _design(r)
    high = np.ceil(cost[i, j] * 1e9).astype(np.int64) + 1
    res = linprog(2 * counts, A_ub=A, b_ub=-high, bounds=(None, None), method="highs")
    if not res.success:
        return simulation_budget(cost, counts)["upper"]
    u = np.ceil(2 * res.x).astype(np.int64)
    u += max(0, int((2 * high - u[i] - u[j]).max()) + 1) // 2
    if np.any(u[i] + u[j] < 2 * high):
        raise ArithmeticError("Infeasible bandwidth dual")
    return np.nextafter(int(counts @ u) / (int(counts.sum()) * 1e9), np.inf)


# S8.11. Uniformly weighted empirical transport and the two full-sample rules.
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist, squareform
from scipy.stats import beta
import pandas as pd


def cyclic_assignment(cost):
    """Enclose the transport optimum for the stored symmetric feature costs."""
    s = len(cost)
    if not (
        2 <= s <= 4000
        and cost.shape == (s, s)
        and np.array_equal(cost, cost.T)
        and cost.min() >= 0
        and cost.max() <= 2
    ):
        raise ValueError("Expected symmetric costs in [0, 2].")
    scale = 2**36
    upper = np.ceil(scale * cost).astype(np.int64)
    rows, perm = linear_sum_assignment(upper, maximize=True)
    matched = upper[rows, perm]

    # Tightness on the assignment gives v[p[k]] = matched[k] - u[k].
    # Relax u[i] >= u[k] + upper[i,p[k]] - matched[k] using symmetry.
    u = matched // 2
    active = rows
    for _ in range(s):
        bound = (upper[perm[active]] + (u[active] - matched[active])[:, None]).max(axis=0)
        active = np.flatnonzero(bound > u)
        if not active.size:
            break
        u[active] = bound[active]
    v = np.empty_like(u)
    v[perm] = matched - u
    h = u + v  # twice the symmetric potential
    if (h < 0).any() or (h >= 2**56).any():
        raise ArithmeticError("Invalid transport potential.")
    for j in range(0, s, 96):
        if np.any(h[j : j + 96, None] + h < 2 * upper[j : j + 96]):
            raise ArithmeticError("Uncovered transport constraint.")
    high = sum(map(int, h))
    low = sum(map(int, np.floor(scale * cost[rows, perm])))
    if high != int(matched.sum()) or low > high:
        raise ArithmeticError("Assignment and dual objectives disagree.")
    return np.nextafter(low / (s * scale), -np.inf), np.nextafter(high / (s * scale), np.inf)


def cyclic_calibration(x, y, rng):
    """Compute the two cutoffs from the same 399 Gaussian reference draws."""
    n, s = len(x), 2 * len(x)
    sq = pdist(np.vstack((x, y)), "sqeuclidean")
    if sq.min() <= 0:
        raise ValueError("Expected distinct pooled observations.")
    kernel = np.exp(-squareform(sq) / (2 * 2.5**2))
    signs = np.r_[np.ones(n), -np.ones(n)]
    statistic = float(signs @ (kernel @ signs) / n)
    marginal = kernel.mean(axis=1)
    mean = float(marginal.mean())
    gram = np.asarray((kernel - marginal[:, None] - marginal + mean) / s, order="F")
    eig = eigh(gram, eigvals_only=True, check_finite=False, overwrite_a=True)
    if eig[0] < -1e-11 or abs(1 - mean - eig.sum()) > 2e-11 or mean >= 1:
        raise ArithmeticError("Invalid centred kernel spectrum.")
    b = 4 * np.maximum(eig[::-1], 0)
    lower, upper = cyclic_assignment(2 - 2 * kernel)
    tau = min(upper, float(b.sum()), 2.0)
    g = fill_spectrum(b, tau)
    draws = rng.standard_normal((399, s)) ** 2
    qb, qg = draws @ b, draws @ g
    hybrid = np.minimum(qb, np.maximum(2 * tau, qg))
    ce, ct, cg = [float(np.partition(a, 379)[379]) for a in (qb, hybrid, qg)]
    if upper - lower > 1e-8 or ct > ce or abs(ct - min(ce, max(2 * tau, cg))) > 1e-11:
        raise ArithmeticError("Check the assignment certificate and nested cutoffs.")
    return dict(
        T_N=statistic,
        spectral_cutoff=ce,
        transport_cutoff=ct,
        reject_spectral=int(statistic > ce),
        reject_transport=int(statistic > ct),
        transport_only=int(ct < statistic <= ce),
        spectral_only=int(ce < statistic <= ct),
        relative_cut_reduction_pct=100 * (ce - ct) / ce,
        at_trace_floor=int(ct == 2 * tau and ct < ce),
        strict_cut_reduction=int(ct < ce),
        spectral_above_twice_tau=int(ce > 2 * tau),
        q_filled=cg,
        tau_lower=lower,
        tau_upper=upper,
        tau_used=tau,
        certificate_gap=upper - lower,
        trace_reduction_pct=100 * (1 - tau / (4 * (1 - mean))),
    )


def cyclic_summary(df):
    """Tabulate the paired decisions, their uncertainty and the first tested N at 80%."""
    if (
        len(df) != 9000
        or df.duplicated(["cell", "rep"]).any()
        or not (df.transport_cutoff <= df.spectral_cutoff).all()
        or not (df.transport_only == df.reject_transport - df.reject_spectral).all()
    ):
        raise ValueError("Incomplete or inconsistent cyclic experiment.")
    rows = []
    for (cell, n, rho, phase), group in df.groupby(["cell", "N", "rho", "phase"]):
        m = len(group)
        if m != 500:
            raise ValueError(f"Expected 500 replicates for cell {cell}.")
        row = dict(cell=cell, N=n, rho=rho, phase=phase, reps=m)
        for name, field in (
            ("spectral", "reject_spectral"),
            ("transport", "reject_transport"),
            ("extra", "transport_only"),
        ):
            k = int(group[field].sum())
            row[name + "_count"] = k
            row[name + "_rate"] = k / m
            for family, label in ((1, "point95"), (18, "family95")):
                tail = 0.05 / (2 * family)
                key = name + "_" + label
                row[key + "_lo"] = beta.ppf(tail, k, m - k + 1) if k else 0.0
                row[key + "_hi"] = beta.isf(tail, k + 1, m - k) if k < m else 1.0
        row["reverse_count"] = int(group.spectral_only.sum())
        for key in (
            "relative_cut_reduction_pct",
            "spectral_cutoff",
            "transport_cutoff",
            "trace_reduction_pct",
            "tau_used",
        ):
            qs = group[key].quantile([0.25, 0.50, 0.75])
            for suffix, value in zip(("_q1", "_median", "_q3"), qs):
                row[key + suffix] = value
        for key in ("strict_cut_reduction", "at_trace_floor", "spectral_above_twice_tau"):
            row[key + "_count"] = int(group[key].sum())
        row["max_certificate_gap"] = group.certificate_gap.max()
        rows.append(row)
    cells = pd.DataFrame(rows)
    grid = []
    for rho, group in cells[cells.phase == "rotation"].groupby("rho"):
        for method in ("spectral", "transport"):
            first = group.loc[group[method + "_rate"] >= 0.80, "N"].min()
            lower = group.loc[group[method + "_family95_lo"] >= 0.80, "N"].min()
            grid.append(
                dict(
                    rho=rho,
                    method="Full-" + method.title(),
                    first_tested_N_at_80pct=first,
                    first_tested_N_simultaneous_lower_at_80pct=lower,
                )
            )
    return {"cyclic5_cell_summary": cells, "cyclic5_sample_size_80": pd.DataFrame(grid)}
