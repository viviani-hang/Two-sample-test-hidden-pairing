"""Run the numerical studies in Sections 6–7 and Supplement S8."""

import os

for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"

import argparse, shutil, tempfile, time, subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from math import sqrt, fsum
from scipy.special import ndtri
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import norm
import transport as tr
import block as bl
import real_data

ROOT = Path(__file__).resolve().parent

ALPHA = 0.05
SEED = 2026111501
Z = norm.isf(ALPHA)
SIZES = [15, 25, 40, 60, 90, 135, 200, 300, 450, 675]
COUPLINGS = ["observed", "independent", "max_trace"]
CASES = ["attenuated", "equal_mean_shape"]
GAUSSIAN_METHODS = ["Block", "Block-SV", "Full-Strict", "Full-Spectral", "Full-Transport"]
SCALARS = ["Full-DKW", "Mean-Envelope"]
CAL_REPS = 499
EVAL_REPS = 300
REFERENCE = 399


def parallel(function, jobs, workers, label):
    """Return results in design order even when tasks finish out of order."""
    out = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(function, job): i for i, job in enumerate(jobs)}
        for n, job in enumerate(as_completed(futures), 1):
            out[futures[job]] = job.result()
            if n == 1 or n % 5 == 0 or n == len(jobs):
                print(f"{label}: {n}/{len(jobs)}", flush=True)
    return out


# Glucose laws. The two moderate alternatives share the original null.
def make_models(folder):
    folder.mkdir(exist_ok=True, parents=True)
    values, x, y, kernel = real_data.data_model()
    s = len(values)
    counts_x = np.bincount(x, minlength=s)
    counts_y = np.bincount(y, minlength=s)
    pooled = counts_x + counts_y
    cert = tr.symmetric_transport(2 - 2 * kernel, pooled, return_plan=True)
    null = cert["flow2"] / (2 * pooled.sum())
    ix = np.flatnonzero(counts_x)
    iy = np.flatnonzero(counts_y)
    altcert = tr.transport(
        (2 - 2 * kernel)[np.ix_(ix, iy)], counts_x[ix], counts_y[iy], return_plan=True
    )
    alt = np.zeros((s, s))
    alt[np.ix_(ix, iy)] = altcert["flow"] / counts_x.sum()
    np.savez_compressed(
        folder / "model.npz",
        values=values,
        x=x,
        y=y,
        kernel=kernel,
        counts_x=counts_x,
        counts_y=counts_y,
        null_max_trace=null,
        alt_max_trace=alt,
    )

    moderate = tr.construct_models((values, x, y, kernel))
    np.savez_compressed(folder / "models.npz", **moderate)
    laws = pd.DataFrame(
        dict(
            value=values,
            P=counts_x / len(x),
            Q=counts_y / len(y),
            pooled=moderate["pooled"],
            attenuated_P=moderate["left"][0],
            attenuated_Q=moderate["right"][0],
            shape_P=moderate["left"][1],
            shape_Q=moderate["right"][1],
        )
    )
    return {"glucose_laws": laws, "glucose_contrasts": tr.glucose_contrasts(moderate, CASES)}


def cohort(rng, model, n, coupling, null):
    x0 = model["x"]
    y0 = model["y"]
    s = len(model["values"])
    if coupling == "observed":
        z = rng.integers(0, len(x0), n)
        x = x0[z].copy()
        y = y0[z].copy()
        if null:
            switch = rng.integers(0, 2, n).astype(bool)
            old = x[switch].copy()
            x[switch] = y[switch]
            y[switch] = old
    elif coupling == "independent":
        if null:
            p = (model["counts_x"] + model["counts_y"]) / (2 * len(x0))
            x = rng.choice(s, n, p=p)
            y = rng.choice(s, n, p=p)
        else:
            x = rng.choice(s, n, p=model["counts_x"] / len(x0))
            y = rng.choice(s, n, p=model["counts_y"] / len(y0))
    else:
        p = model["null_max_trace" if null else "alt_max_trace"]
        z = rng.choice(s * s, n, p=p.ravel())
        x = z // s
        y = z % s
    return x[rng.permutation(n)], y[rng.permutation(n)]


def draw_cohort(rng, model, n, case_index, coupling_index):
    s = len(model["values"])
    if coupling_index == 0:
        x = rng.choice(s, n, p=model["left"][case_index])
        y = rng.choice(s, n, p=model["right"][case_index])
    else:
        prob = model["plans"][case_index].ravel()
        prob = prob / prob.sum()
        ids = rng.choice(s * s, n, p=prob)
        x = ids // s
        y = ids % s
    return x[rng.permutation(n)], y[rng.permutation(n)]


def glucose_cell(task):
    folder, phase, ni, ci = task
    n = SIZES[ni]
    moderate = phase in CASES
    if moderate:
        key = [2026111601, CASES.index(phase), ci, ni]
        law = COUPLINGS[ci + 1]
    else:
        key = [2026111503, ["calibration", "null", "alternative"].index(phase), ni, ci]
        law = COUPLINGS[ci]
    with np.load(folder / ("models.npz" if moderate else "model.npz")) as f:
        model = {k: f[k] for k in f.files}
    rng = np.random.default_rng(np.random.SeedSequence(key))
    refs = np.random.default_rng(np.random.SeedSequence(key + [991]))
    K = model["kernel"]
    records = []
    for rep in range(CAL_REPS if phase == "calibration" else EVAL_REPS):
        if moderate:
            x, y = draw_cohort(rng, model, n, CASES.index(phase), ci)
        else:
            x, y = cohort(rng, model, n, law, phase != "alternative")
        score = bl.observed_scores(x, y, K)
        counts = np.bincount(np.r_[x, y], minlength=len(K))
        active = np.flatnonzero(counts)
        cuts = tr.full_thresholds(
            K[np.ix_(active, active)], counts[active], rng=refs, reference_draws=REFERENCE
        )
        T = score["full_statistic"]
        record = dict(
            rep=rep + 1,
            N=n,
            phase=phase,
            coupling=law,
            full_statistic=T,
            transport_trace=cuts["transport_trace"],
            spectral_cutoff=cuts["Full-Spectral"],
            transport_cutoff=cuts["Full-Transport"],
        )
        for method in GAUSSIAN_METHODS[:2]:
            record[method] = score[method] / Z
        for method in GAUSSIAN_METHODS[2:]:
            record[method] = T / cuts[method] if cuts[method] > 0 else 0.0
        if not moderate and phase == "alternative":
            record["Full-DKW"] = tr.scalar_scores(x, y, model["values"])["Full-DKW"]
        elif phase != "calibration":
            record.update(tr.scalar_scores(x, y, model["values"]))
        assert record["Full-Transport"] + 1e-10 >= record["Full-Spectral"]
        records.append(record)
    path = folder / f"{phase}_{n}_{law}.csv"
    pd.DataFrame(records).to_csv(path, index=False)
    return path


def run_glucose(folder, workers):
    laws = make_models(folder)
    jobs = [
        (folder, phase, ni, ci)
        for ni in reversed(range(len(SIZES)))
        for phase in ["calibration", "null", "alternative", *CASES]
        for ci in range(2 if phase in CASES else 3)
    ]
    parallel(glucose_cell, jobs, workers, "Glucose")
    return laws


def summarise_glucose(folder):
    """Compute all cutoffs on the calibration draws and evaluate on held-out draws."""
    read = lambda p: pd.read_csv(p, keep_default_na=False, float_precision="round_trip")
    thresholds = {}
    calibration = []
    kernel, scalar, moderate, gains, null = [], [], [], [], []
    rank = int(np.ceil((CAL_REPS + 1) * (1 - ALPHA))) - 1
    for n in SIZES:
        for method in GAUSSIAN_METHODS:
            if method == "Full-Strict":
                continue
            cuts = [
                np.partition(read(folder / f"calibration_{n}_{law}.csv")[method].to_numpy(), rank)[
                    rank
                ]
                for law in COUPLINGS
            ]
            thresholds[n, method] = max(cuts)
            calibration.append(
                dict(
                    N=n,
                    method=method,
                    observed=cuts[0],
                    independent=cuts[1],
                    max_trace=cuts[2],
                    cutoff_multiplier=max(cuts),
                )
            )
        for phase in ("null", "alternative", *CASES):
            for law in COUPLINGS:
                is_mod = phase in CASES
                if is_mod and law == "observed":
                    continue
                df = read(folder / f"{phase}_{n}_{law}.csv")
                if len(df) != EVAL_REPS:
                    raise ValueError("Missing evaluation cohorts.")
                if ((df["Full-Spectral"] > 1) & (df["Full-Transport"] <= 1)).any():
                    raise ValueError("Nested rejection check failed.")
                group = {"case": phase} if is_mod else {"phase": phase}
                for method in GAUSSIAN_METHODS + SCALARS:
                    if method not in df:
                        continue
                    for mode in (
                        ["native", "reference_matched"] if (n, method) in thresholds else ["native"]
                    ):
                        cut = 1 if mode == "native" else thresholds[n, method]
                        k = int((df[method] > cut).sum())
                        m = len(df)
                        lo, hi = bl.cp(k, m)
                        fam = 40 if is_mod else 30
                        low, high = bl.cp(k, m, ALPHA / fam)
                        row = dict(
                            **group,
                            N=n,
                            coupling=law,
                            method=method,
                            calibration=mode,
                            rejects=k,
                            reps=m,
                            rate=k / m,
                            lo=lo,
                            hi=hi,
                        )
                        if phase == "null":
                            null.append(row.copy())
                        if is_mod or method in SCALARS:
                            row.update(lo_simultaneous=low, hi_simultaneous=high)
                            if is_mod:
                                moderate.append(row)
                            elif method == "Full-DKW":
                                scalar.append(row)
                        else:
                            row.update(
                                lo_simultaneous_size_coupling=low,
                                hi_simultaneous_size_coupling=high,
                            )
                            kernel.append(row)
                if is_mod:
                    add = (df["Full-Transport"] > 1) & (df["Full-Spectral"] <= 1)
                    k, m = int(add.sum()), len(df)
                    lo, hi = bl.cp(k, m)
                    low, high = bl.cp(k, m, ALPHA / 40)
                    gains.append(
                        dict(
                            case=phase,
                            coupling=law,
                            N=n,
                            additional_rejects=k,
                            reps=m,
                            gain=k / m,
                            lo=lo,
                            hi=hi,
                            lo_simultaneous=low,
                            hi_simultaneous=high,
                        )
                    )
    return dict(
        kernel_followup_summary=pd.DataFrame(kernel),
        original_dkw_summary=pd.DataFrame(scalar),
        kernel_reference_calibration=pd.DataFrame(calibration),
        moderate_shape_summary=pd.DataFrame(moderate),
        moderate_shape_paired_gain=pd.DataFrame(gains),
        null_size_univariate=pd.DataFrame(null),
    )


BINARY_METHODS = ["Block", "Block-adj", "Block-SV", "Split", "Full-LF", "Full-Hoeffding", "ED-ind"]


def binary_counts(rng, n, b, theta, t, reps):
    sizes, _ = bl.blocks(n, b)
    px = 0.5 + t / 4
    x = rng.binomial(sizes, px, size=(reps, b))
    xu = x.sum(axis=1)
    ppp = (1 + theta) / 4
    pmp = (1 - theta - t) / 4
    total = rng.binomial(xu, ppp / px) + rng.binomial(n - xu, pmp / (1 - px))
    left = total.copy()
    remaining = n
    y = np.empty_like(x)
    for j, m in enumerate(sizes[:-1]):
        y[:, j] = rng.hypergeometric(left, remaining - left, m)
        left -= y[:, j]
        remaining -= m
    y[:, -1] = left
    overlap = rng.hypergeometric(x, sizes - x, y)
    return x, y, overlap, sizes


def binary():
    n = 6400
    b = 18
    reps = 10000
    cuts = dict.fromkeys(BINARY_METHODS, Z)
    cuts.update(
        {
            "Block-adj": bl.adjusted_cutoff(b, 1),
            "Full-LF": np.sqrt(3.2) * norm.isf(0.025),
            "Full-Hoeffding": np.sqrt(8 * np.log(40)),
            "ED-ind": norm.isf(0.025) ** 2,
        }
    )
    configs = [("null", float(round(t, 1)), 0.0) for t in np.linspace(-0.6, 0.6, 13)]
    configs += [
        (path, theta, float(h))
        for path in ["root", "block"]
        for theta in [-0.6, 0.0, 0.6]
        for h in np.arange(0.5, 5.01, 0.5)
    ]
    rows = []
    for i, (path, theta, h) in enumerate(configs):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, i]))
        t = h / np.sqrt(n) * (b**0.25 if path == "block" else 1)
        x, y, o, sz = binary_counts(rng, n, b, theta, t, reps)
        scores = bl.binary_scores(x, y, o, sz)
        rows += bl.summarize(scores, cuts, dict(cell=i, path=path, theta=theta, h=h, t=t, N=n, B=b))

    return pd.DataFrame(rows)


# Five-dimensional experiments and paired comparisons across block counts.
def continuous_design():
    jobs = []
    for model, rhos, alternatives in [
        ("Gaussian", [-0.3, 0.0, 0.3], ["null", "location", "scale"]),
        ("Cyclic", [-0.45, 0.0, 0.45], ["null", "rotation"]),
    ]:
        for n in (100, 300, 500):
            for rho in rhos:
                for alt in alternatives:
                    jobs.append((len(jobs), model, n, rho, alt))
    return jobs


def continuous_cohort(rng, n, model, rho, alternative):
    """Draw paired vectors before independently permuting the two lists."""
    if model == "Gaussian":
        x = rng.normal(size=(n, 5))
        y = rho * x + np.sqrt(1 - rho * rho) * rng.normal(size=(n, 5))
        if alternative == "location":
            y += 0.2
        elif alternative == "scale":
            y *= 1.25
    else:
        a = rng.integers(0, 3, n)
        j = rng.choice(3, n, p=[1 / 3, (1 + rho) / 3, (1 - rho) / 3])
        angles = 2 * np.pi * np.arange(3) / 3
        centers = np.zeros((3, 5))
        centers[:, 0], centers[:, 1] = 2.5 * np.cos(angles), 2.5 * np.sin(angles)
        x = centers[a] + 0.65 * rng.normal(size=(n, 5))
        y = centers[(a + j) % 3] + 0.65 * rng.normal(size=(n, 5))
        if alternative == "rotation":
            c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
            y[:, :2] = y[:, :2] @ np.array([[c, -s], [s, c]]).T
    return x[rng.permutation(n)], y[rng.permutation(n)]


def continuous_cell(job):
    cell, model, n, rho, alt = job
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 2, cell]))
    reps, baseline = 500, int(n ** (1 / 3))
    counts = (baseline, 10, 17) if n == 300 else (baseline,)
    methods = ("Block", "Block-adj", "Block-SV", "Split")
    scores = {b: {m: np.empty(reps) for m in methods} for b in counts}
    dx, dy, dxy = (np.empty((n, n)) for _ in range(3))
    for rep in range(reps):
        x, y = continuous_cohort(rng, n, model, rho, alt)
        cdist(x, x, out=dx)
        cdist(y, y, out=dy)
        cdist(x, y, out=dxy)
        for b in counts:
            for method, value in bl.dense_scores(dx, dy, dxy, b).items():
                scores[b][method][rep] = value

    # Two 97.5% binomial intervals give a conservative paired 95% interval.
    rates, paired, reference = [], [], {}
    for b in counts:
        cuts = dict.fromkeys(methods, Z)
        cuts["Block-adj"] = bl.adjusted_cutoff(b, 5)
        meta = dict(cell=cell, model=model, N=n, B=b, rho=rho, alternative=alt)
        rows = bl.summarize(scores[b], cuts, meta)
        if b == baseline:
            main = rows
        if n != 300:
            continue
        for row in rows:
            method = row["method"]
            keys = dict(**meta, method=method, reps=reps)
            rates.append(
                dict(
                    **keys,
                    min_block_size=n // b,
                    max_block_size=(n + b - 1) // b,
                    cutoff=cuts[method],
                    rejects=row["rejects"],
                    rate=row["rate"],
                    lo_pointwise95=row["lo"],
                    hi_pointwise95=row["hi"],
                )
            )
            decision = scores[b][method] > cuts[method]
            if b == baseline:
                reference[method] = decision
                continue
            added = int((decision & ~reference[method]).sum())
            lost = int((reference[method] & ~decision).sum())
            a_lo, a_hi = bl.cp(added, reps, 0.025)
            l_lo, l_hi = bl.cp(lost, reps, 0.025)
            paired.append(
                dict(
                    **keys,
                    baseline_B=baseline,
                    current_only_rejects=added,
                    baseline_only_rejects=lost,
                    difference=(added - lost) / reps,
                    lo_pointwise95=a_lo - l_hi,
                    hi_pointwise95=a_hi - l_lo,
                )
            )
    return main, rates, paired


def run_continuous(workers):
    results = parallel(continuous_cell, continuous_design(), workers, "Five-dimensional models")
    keys = ("continuous", "block_number_rejection_rates", "block_paired_differences")
    return {
        key: pd.DataFrame([row for group in groups for row in group])
        for key, groups in zip(keys, zip(*results))
    }


# S8.11. Use the same cohorts as in the continuous experiment.
def cyclic_cell(task):
    cell, model, n, rho, phase = task

    rng = np.random.default_rng([SEED, 2, cell])
    records = []
    for rep in range(500):
        x, y = continuous_cohort(rng, n, model, rho, phase)
        reference = np.random.default_rng([2026111801, cell, rep])
        records.append(
            dict(
                cell=cell,
                N=n,
                rho=rho,
                phase=phase,
                rep=rep,
                **tr.cyclic_calibration(x, y, reference),
            )
        )
    df = pd.DataFrame(records)

    return df


def run_cyclic(workers):

    jobs = [job for job in continuous_design() if job[1] == "Cyclic"]
    frames = parallel(cyclic_cell, jobs[::-1], workers, "Cyclic mixture")
    return tr.cyclic_summary(pd.concat(frames[::-1], ignore_index=True))


class _BandwidthRNG:
    """R's Mersenne-Twister initialisation, Rejection sampling and normal Inversion."""

    def __init__(self, seed):
        # R discards 50 warm-up words and replaces the next with the position 624.
        state = np.empty(624, dtype=np.uint32)
        word = int(seed)
        for i in range(-51, 624):
            word = (69069 * word + 1) & 0xFFFFFFFF
            if i >= 0:
                state[i] = word
        self.mt = np.random.MT19937(0)
        self.mt.state = {"bit_generator": "MT19937", "state": {"key": state, "pos": 624}}

    def uniform(self, n):
        u = self.mt.random_raw(n) * (2.0**-32)
        u[u == 0] = 0.5 / (2**32 - 1)
        return u

    def shuffle(self, values):
        # For these sample sizes a single 16-bit chunk suffices for each proposal.
        remaining = list(range(len(values)))
        order = []
        raw = self.mt.random_raw
        for n in range(len(values), 0, -1):
            mask = (1 << (n - 1).bit_length()) - 1
            j = (raw() >> 16) & mask
            while j >= n:
                j = (raw() >> 16) & mask
            order.append(remaining[j])
            remaining[j] = remaining[n - 1]
        return values[order]

    def normal_squares(self, nr):
        # Inversion uses two uniforms per variate. R fills matrices by column.
        u = self.uniform(2 * nr * 999).reshape(-1, 2)
        p = (np.floor(u[:, 0] * 2**27) + u[:, 1]) * (2.0**-27)
        return np.square(ndtri(p)).reshape(nr, 999, order="F")


def bandwidth_draws(n, eta, alternative, seed, repeats):
    """Yield two independently reordered samples and their shared reference draws."""
    if n not in (200, 800) or alternative not in ("Null", "Shift", "Scale"):
        raise ValueError("Unexpected bandwidth design")
    values, xi, yi, _ = real_data.data_model()
    px = np.bincount(xi, minlength=len(values)) / len(xi)
    py = np.bincount(yi, minlength=len(values)) / len(yi)
    pooled = (px + py) / 2
    pooled /= fsum(pooled)
    mu = fsum(pooled * values)
    cdf = np.array([fsum(pooled[: i + 1]) for i in range(len(values))])
    cdf[-1] = 1.0
    rng = _BandwidthRNG(seed)
    for _ in range(repeats):
        latent, selector, independent = rng.uniform(3 * n).reshape(3, n)
        x = values[np.searchsorted(cdf, latent, side="right")]
        u = np.where(selector < eta, 1 - latent, independent)
        y = values[np.searchsorted(cdf, u, side="right")]
        if alternative == "Shift":
            y = y + 4
        elif alternative == "Scale":
            y = mu + 1.25 * (y - mu)
        x, y = rng.shuffle(x), rng.shuffle(y)
        yield x, y, rng.normal_squares(len(np.unique(np.r_[x, y])))


def _bandwidth_cell(job):
    n, eta, alternative, seed, repeats = job
    totals = np.zeros((4, 4), dtype=int)
    for x, y, normals2 in bandwidth_draws(*job):
        totals += np.asarray(bl.bandwidth_scores(x, y, normals2), dtype=int)
    kernels = ("Energy", "Gaussian 12.5", "Gaussian 25", "Gaussian 50")
    methods = ("Block", "Block-SV", "Full-Spectral", "Full-Transport")
    b = int(np.cbrt(n))
    return [
        dict(
            N=n,
            B=b,
            eta=eta,
            alternative=alternative,
            kernel=k,
            method=m,
            reject=totals[i, j],
            replicates=repeats,
            rate=totals[i, j] / repeats,
        )
        for i, k in enumerate(kernels)
        for j, m in enumerate(methods)
    ]


def run_bandwidth(workers):
    """Run both sample sizes, four couplings and three scenarios with 500 cohorts each."""
    design = [
        (n, eta, alt)
        for n in (200, 800)
        for eta in (0, 0.2, 0.8, 1)
        for alt in ("Null", "Shift", "Scale")
    ]
    jobs = [(*cfg, 202611261 + j, 500) for j, cfg in enumerate(design)]
    batches = parallel(_bandwidth_cell, jobs[::-1], workers, "Bandwidth")[::-1]
    return pd.DataFrame([row for batch in batches for row in batch])


# Growing binary model. There are 150 signed cells.
PRIMARY = [1000, 8000, 64000, 512000, 4000000]
COMPANION = [800, 6400, 51200, 409600, 3276800]
LEVEL = 0.05
H = 2.0
A = 1.0
R0 = 0.6
THETA = [-0.6, 0.0, 0.6]
REPS = 10000
BATCH = 500
STREAM = 9
GROWING_METHODS = ["Block", "Block-SV", "Split", "Full-LF"]
CUTS = np.array([norm.isf(LEVEL)] * 3 + [sqrt(2 * (1 + R0)) * norm.isf(LEVEL / 2)])


def cube(n):
    b = round(n ** (1 / 3))
    while b**3 > n:
        b -= 1
    while (b + 1) ** 3 <= n:
        b += 1
    return b


def sizes(n):
    b = cube(n)
    s = np.full(b, n // b, dtype=np.int64)
    s[: n % b] += 1
    return s


def table(n, theta, t, a=A):
    # The first category is +1. a is in probability units, as in the
    # manuscript's local table. t is the difference of sign MEANS.
    x = 0.5 + a / sqrt(n) + t / 4
    y = 0.5 + a / sqrt(n) - t / 4
    m = np.outer([x, 1 - x], [y, 1 - y]) + theta / 4 * np.array([[1.0, -1.0], [-1.0, 1.0]])
    if not (np.min(m) > 0 and np.isclose(m.sum(), 1)):
        raise ValueError(m)
    return m


def counts(rng, s, m, reps):
    n = int(s.sum())
    p = m[0].sum()
    x = rng.binomial(s, p, size=(reps, len(s)))
    xu = x.sum(1)
    rem = rng.binomial(xu, m[0, 0] / p) + rng.binomial(n - xu, m[1, 0] / (1 - p))
    y = np.empty_like(x)
    left = n
    for j, k in enumerate(s[:-1]):
        y[:, j] = rng.hypergeometric(rem, left - rem, k)
        rem -= y[:, j]
        left -= k
    y[:, -1] = rem
    o = rng.hypergeometric(x, s - x, y)
    return x, y, o


def cells():
    return [
        (n, c, path, sgn)
        for n in sorted(PRIMARY + COMPANION)
        for c in range(3)
        for path in range(3)
        for sgn in ([0] if path == 0 else [-1, 1])
    ]


def tsignal(n, p, sign):
    return sign * H * (cube(n) ** 0.25 if p == 2 else 1) / sqrt(n)


def run_cell(cell):
    n, c, p, sgn = cell
    seed = [SEED, STREAM, n, c, p, sgn + 1]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    s = sizes(n)
    m = table(n, THETA[c], tsignal(n, p, sgn))
    store = np.empty((REPS, len(GROWING_METHODS)), dtype="float64")
    for i in range(0, REPS, BATCH):
        sl = slice(i, min(REPS, i + BATCH))
        x, y, o = counts(rng, s, m, sl.stop - i)
        store[sl] = bl.growth_scores(x, y, o, s)
    assert not np.isnan(store).any()

    return (store > CUTS).sum(0)


def growing_binary(workers):
    signed = []
    pooled = []
    jobs = cells()
    for (n, ic, p, s), k in zip(jobs, parallel(run_cell, jobs, workers, "Growing binary")):
        tt = tsignal(n, p, s)
        m = table(n, THETA[ic], tt)
        limit = bl.growth_limit(THETA[ic], p, H, CUTS, LEVEL)
        exact, tail = bl.direct_full(n, m, CUTS[3])
        for j, method in enumerate(GROWING_METHODS):
            lo, hi = bl.cp(int(k[j]), REPS)
            signed.append(
                dict(
                    grid="primary" if n in PRIMARY else "companion",
                    N=n,
                    B=cube(n),
                    theta=THETA[ic],
                    a=A,
                    h=0 if not p else H,
                    path=["null", "root", "block"][p],
                    sign=s,
                    sign_mean_diff=tt,
                    method=method,
                    rejects=int(k[j]),
                    reps=REPS,
                    rate=k[j] / REPS,
                    lo=lo,
                    hi=hi,
                    limit=limit[j],
                    full_LF_numerical=exact if j == 3 else np.nan,
                    omitted_mass=tail if j == 3 else np.nan,
                )
            )
    df = pd.DataFrame(signed)
    key = ["grid", "N", "B", "theta", "a", "h", "path", "method"]
    for row, g in df.groupby(key, sort=True):
        v = dict(zip(key, row))
        k = int(g.rejects.sum())
        m = int(g.reps.sum())
        lo, hi = bl.cp(k, m)
        pooled.append(
            dict(
                **v,
                rejects=k,
                reps=m,
                rate=k / m,
                lo=lo,
                hi=hi,
                limit=g.limit.iloc[0],
                full_LF_numerical=g.full_LF_numerical.mean(),
                symmetric_directions=bool(len(g) == 2),
            )
        )
    d = pd.DataFrame(pooled)
    f = df[df.method == "Full-LF"]
    z = []
    for _, row in f.iterrows():
        lo, hi = bl.cp(int(row.rejects), int(row.reps), 0.01 / len(f))
        z.append(lo - 2e-12 <= row.full_LF_numerical <= hi + 2e-12)

    if not all(z):
        raise ArithmeticError("Full-LF failed its simultaneous binomial check.")
    return dict(binary_growing_power=d, binary_growing_signed_cells=df)


def paper_tables(data):
    """Build the numerical tables in the article and supplement from simulation results."""
    from decimal import Decimal, ROUND_HALF_UP

    tables = {}
    dash = "\u2013"
    laws = {
        "observed": "Observed links",
        "independent": "Independent",
        "max_trace": "Maximum trace",
    }
    cases = {"attenuated": "Attenuated", "equal_mean_shape": "Shape"}
    methods = [
        "Block",
        "Block-SV",
        "Full-Strict",
        "Full-Spectral",
        "Full-Transport",
        "Full-DKW",
        "Mean-Envelope",
    ]
    spectral, transport = methods[3:5]

    def span(values, digits=1):
        return f"{min(values):.{digits}f}{dash}{max(values):.{digits}f}"

    def pct_range(frame):
        # Round the endpoints once, directly from integer counts, including half ties.
        values = [Decimal(100 * int(k)) / int(n) for k, n in zip(frame.rejects, frame.reps)]
        return dash.join(
            str(x.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
            for x in (min(values), max(values))
        )

    def at_target(frame, lower):
        def first(column):
            hits = frame.loc[frame[column] >= 0.8, "N"]
            return int(hits.min()) if len(hits) else None

        return first("rate"), first(lower)

    # Tables 1 and S1. The two alternatives use the same null for a given N and coupling.
    power = data["moderate_shape_summary"]
    power = power[power.calibration == "native"].groupby(["case", "coupling", "method"])
    size = data["null_size_univariate"]
    native = size[size.calibration == "native"]
    null = native.set_index(["N", "coupling", "method"], verify_integrity=True)
    gains = data["moderate_shape_paired_gain"].set_index(["case", "coupling", "N"])
    gain_rows, threshold_columns = [], {"Method": methods}
    for case, title in cases.items():
        for law in ("independent", "max_trace"):
            sizes, powers, rates = [], {}, {}
            for method in methods:
                cells = power.get_group((case, law, method))
                n, lower = at_target(cells, "lo_simultaneous")
                if method == "Mean-Envelope" and case == "equal_mean_shape":
                    sizes.append(dash + " (mean null)")
                elif n is None:
                    sizes.append(dash)
                elif lower is None:
                    sizes.append(f"{n} ({dash})")
                else:
                    level = null.at[(lower, law, method), "rate"]
                    sizes.append(f"{n} ({lower}) [{level:.1%}]")
                if method in (spectral, transport):
                    powers[method] = cells.set_index("N").loc[135]
                    rates[method] = null.at[(135, law, method), "rate"]
            threshold_columns[f"{title} / {laws[law]}"] = sizes
            gain = gains.loc[(case, law, 135)]
            if powers[transport].rejects - powers[spectral].rejects != gain.additional_rejects:
                raise ValueError(f"Inconsistent paired gain for {case}, {law}")
            gain_rows.append(
                [
                    title,
                    laws[law],
                    135,
                    powers[spectral].rate * 100,
                    powers[transport].rate * 100,
                    rates[spectral] * 100,
                    rates[transport] * 100,
                    gain.gain * 100,
                    gain.lo_simultaneous * 100,
                    gain.hi_simultaneous * 100,
                ]
            )
    tables["Table 1"] = pd.DataFrame(
        gain_rows,
        columns=[
            "Alternative",
            "Coupling",
            "N",
            "Spectral power (%)",
            "Transport power (%)",
            "Spectral size (%)",
            "Transport size (%)",
            "Gain (pp)",
            "95% lower (pp)",
            "95% upper (pp)",
        ],
    ).round(1)
    tables["Table S1"] = pd.DataFrame(threshold_columns)

    # Population cutoffs and the original glucose contrast.
    pop = data["population"][["categories", "feasible", "hybrid", "analytic"]].copy()
    pop.columns = ["Categories", "Lower bound q_g", "Hybrid upper c_T", "Analytic upper c_+"]
    tables["Table S2"] = pop.sort_values("Categories").reset_index(drop=True).round(3)
    limits = native.groupby("method").rate.agg(["min", "max"]).loc[methods[:5]].reset_index()
    limits.columns = ["Method", "Min null rate", "Max null rate"]
    tables["Table S3"] = limits.round(3)

    kernel = data["kernel_followup_summary"]
    dkw = data["original_dkw_summary"]

    def first_sizes(method, calibration):
        frame = dkw if method == "Full-DKW" else kernel
        lower = "lo_simultaneous" if method == "Full-DKW" else "lo_simultaneous_size_coupling"
        grid = frame[
            (frame.phase == "alternative")
            & (frame.method == method)
            & (frame.calibration == calibration)
        ]
        result = []
        for law in laws:
            n, bound = at_target(grid[grid.coupling == law], lower)
            result.append(n if n == bound else f"{n or dash} ({bound or dash})")
        return result

    columns = ["Method", *laws.values()]
    tables["Table S4"] = pd.DataFrame(
        [[m, *first_sizes(m, "native")] for m in ("Full-Strict", "Full-DKW")], columns=columns
    )
    recal = {
        m: first_sizes(m, "reference_matched") for m in ("Block", "Block-SV", spectral, transport)
    }
    if recal["Block"] == recal["Block-SV"]:
        recal = {
            "Block and Block-SV": recal["Block"],
            spectral: recal[spectral],
            transport: recal[transport],
        }
    tables["Table S5"] = pd.DataFrame([[m, *v] for m, v in recal.items()], columns=columns)

    # Each S6 triple follows the order of the three coupling columns in S4 and S5.
    counts = size.pivot(index="N", columns=["calibration", "method", "coupling"], values="rejects")
    triples = {"N": counts.index.to_list()}
    for mode, label, rules in [
        ("native", "Native", methods),
        ("reference_matched", "Recal.", ["Block", "Block-SV", spectral, transport]),
    ]:
        for method in rules:
            m = counts[mode][method][list(laws)]
            if method == "Full-Strict" and not m.to_numpy().any():
                continue
            name = label + " " + method
            values = m.astype(int).astype(str).agg("/".join, axis=1).tolist()
            if (
                mode == "reference_matched"
                and method == "Block-SV"
                and values == triples["Recal. Block"]
            ):
                triples["Recal. Block / SV"] = triples.pop("Recal. Block")
            else:
                triples[name] = values
    tables["Table S6"] = pd.DataFrame(triples)

    # Binary and five-dimensional null comparisons.
    binary, cont = data["binary"], data["continuous"]
    bnull = binary[binary.path == "null"].groupby("method").rate
    cnull = cont[cont.alternative == "null"]
    cgroups = cnull.groupby("method").rate
    tables["Table S7"] = pd.DataFrame(
        [
            [
                m,
                span(bnull.get_group(m), 4),
                span(cgroups.get_group(m), 3) if m in cgroups.groups else dash,
            ]
            for m in binary.method.unique()
        ],
        columns=["Method", "Binary null rate", "Continuous null rate"],
    )
    models = []
    for model in ("Gaussian", "Cyclic"):
        frame = (
            cnull[cnull.model == model]
            .pivot(index=["rho", "N", "B"], columns="method", values="rejects")
            .sort_index()
            .reset_index()
        )
        if not models:
            models.append(frame[["N", "B"]])
        elif not models[0].equals(frame[["N", "B"]]):
            raise ValueError("The two continuous null grids do not align")
        models.append(
            frame[["rho", "Block", "Block-adj", "Block-SV", "Split"]].add_prefix(model + " ")
        )
    tables["Table S8"] = pd.concat(models, axis=1).rename_axis(columns=None)

    cy = data["cyclic5_cell_summary"]
    paired = cy.set_index(["N", "rho", "phase"], verify_integrity=True).sort_index()
    rot, base = (paired.xs(phase, level="phase") for phase in ("rotation", "null"))
    reduction = "relative_cut_reduction_pct_median"
    tables["Table S9"] = pd.DataFrame(
        {
            "Null spectral": base.spectral_count,
            "Null transport": base.transport_count,
            "Rotation spectral": rot.spectral_count,
            "Spectral (%)": (100 * rot.spectral_rate).round(1),
            "Rotation transport": rot.transport_count,
            "Transport (%)": (100 * rot.transport_rate).round(1),
            "Extra": rot.extra_count,
            "Gain (pp)": (100 * rot.extra_rate).round(1),
            "95% lower (pp)": (100 * rot.extra_family95_lo).round(2),
            "95% upper (pp)": (100 * rot.extra_family95_hi).round(2),
            "Null cut reduction (%)": base[reduction].round(1),
            "Rotation cut reduction (%)": rot[reduction].round(1),
        }
    ).reset_index()

    growing = []
    for (n, b, grid), group in data["binary_growing_power"].groupby(["N", "B", "grid"]):
        row = {"N": n, "B": b, "Grid": grid}
        for method in ("Block", "Split"):
            for path in ("null", "root", "block"):
                cells = group[(group.method == method) & (group.path == path)]
                row[f"{method} / {path} (%)"] = pct_range(cells)
        growing.append(row)
    tables["Table S10"] = pd.DataFrame(growing)

    scores = data["nhanes_ordering_summary"]
    tables["Table S11"] = pd.DataFrame(
        {
            "Method": scores.method,
            "Median score": scores["median"].round(3),
            "Minimum": scores.minimum.round(3),
            "Maximum": scores.maximum.round(3),
            "Cutoff": scores.cutoff.round(3),
            "Rejections": scores.rejections,
            "Orderings": scores.orderings,
        }
    )
    block = data["block_number_rejection_rates"]
    rows = []
    for b, group in block[block.N == 300].groupby("B"):
        runs = group.groupby(["method", "model", "alternative"])
        for method in ("Block", "Block-SV", "Block-adj", "Split"):
            row = {"B": b, "Method": method}
            for model, alternatives in [
                ("Gaussian", ["null", "location", "scale"]),
                ("Cyclic", ["null", "rotation"]),
            ]:
                for alternative in alternatives:
                    cells = runs.get_group((method, model, alternative))
                    row[f"{model} {alternative} (%)"] = pct_range(cells)
            rows.append(row)
    tables["Table S12"] = pd.DataFrame(rows)

    bw = data["kernel-sensitivity-results"]
    runs = bw[(bw.N == 800) & (bw.B == 9)].rename(
        columns={"reject": "rejects", "replicates": "reps"}
    )
    groups = runs.groupby(["alternative", "method", "kernel"])
    rows = []
    for alt, label in [
        ("Null", "Null"),
        ("Shift", "Shift by 4 mg/dL"),
        ("Scale", "Mean-preserving scale 1.25"),
    ]:
        for method in ("Block", "Block-SV", spectral, transport):
            row = {"Scenario": label, "Method": method}
            for kernel in ("Energy", "Gaussian 12.5", "Gaussian 25", "Gaussian 50"):
                row[kernel + " (%)"] = pct_range(groups.get_group((alt, method, kernel)))
            rows.append(row)
    tables["Table S13"] = pd.DataFrame(rows)
    return tables


def results_from_scratch(workers):
    """Generate every empirical result without loading an earlier workbook or run."""
    checks = bl.verify()
    data = real_data.run_real_data()
    examples = tr.population_examples()
    data["population"] = pd.DataFrame(examples.pop("diffuse"))
    endpoints = examples.pop("rational_endpoint_checks")
    data["three_categories"] = pd.DataFrame([examples])
    data["tail_bounds"] = pd.DataFrame(endpoints)
    data["binary"] = binary()
    data.update(growing_binary(workers))
    data.update(run_continuous(workers))
    data.update(run_cyclic(workers))
    # Different workers read the same fitted laws. Their cell files are temporary.
    with tempfile.TemporaryDirectory(prefix="pairing_") as name:
        folder = Path(name)
        data.update(run_glucose(folder, workers))
        data.update(summarise_glucose(folder))
    data["kernel-sensitivity-results"] = run_bandwidth(workers)
    data["formula_checks"] = pd.DataFrame([checks])
    return data


def theory_table():
    """The unnumbered supplementary table lists the analytic rates from Theorem 7."""
    rows = [
        ("Numerator loop/diagonal bias", "B^(-1/2)", "B^(-1/2)"),
        (
            "Canonical degenerate-sum central limit theorem",
            "B^(-1/2) + N^(-1/2)",
            "B^(-1/2) + N^(-1/2)",
        ),
        ("Studentisation", "N^(-1/4) + B^(-1)", "B^(-1/3)"),
        (
            "Graph collisions and numerator remainder smoothing",
            "B^(-1) + B^(-1/3)",
            "B^(-1) + B^(-1/3)",
        ),
        ("Overall bound", "B^(-1/3) + N^(-1/4)", "B^(-1/3)"),
    ]
    return pd.DataFrame(rows, columns=["Contribution", "Split", "Block / Block-SV"])


TITLES = {
    "Theorem 7 decomposition": "Normal approximation bounds from Theorem 7",
    "Table 1": "Power and size at N = 135",
    "Table S1": "First sample size to reach 80% power",
    "Table S2": "Gaussian cutoffs for equally likely categories",
    "Table S3": "Null rejection rates across 30 glucose settings",
    "Table S4": "First sample size to reach 80% power with finite-sample control",
    "Table S5": "First sample size to reach 80% power after recalibration",
    "Table S6": "Null rejection counts in 300 glucose cohorts per setting",
    "Table S7": "Null rejection rates across the binary and continuous settings",
    "Table S8": "Null rejection counts in 500 five-dimensional cohorts",
    "Table S9": "Full-sample calibration for the cyclic mixture",
    "Table S10": "Rejection rates across three sign covariances",
    "Table S11": "Glucose scores across 500 random orderings",
    "Table S12": "Sensitivity to the block count at N = 300",
    "Table S13": "Sensitivity to kernel and bandwidth at N = 800",
}

NOTES = {
    "Theorem 7 decomposition": "Analytic orders under fixed moment bounds with κ² bounded away from zero for Block.",
    "Table 1": "Gains and simultaneous 95% intervals are in percentage points. Each cell uses 300 cohorts.",
    "Table S1": "Parentheses give the first N at which the simultaneous lower bound reaches 80%. Brackets give the null rate at that N.",
    "Table S2": "The transposition coupling attains the lower bound at level 0.05.",
    "Table S3": "Each cell uses 300 cohorts and the native cutoff.",
    "Table S4": "All three simultaneous lower bounds also reach 80% at the reported sizes.",
    "Table S5": "Parentheses give the first sample size at which the simultaneous lower bound reaches 80%.",
    "Table S6": "Each triple gives counts for observed pairs, independence and maximum trace, in that order.",
    "Table S7": "Each binary setting uses 10,000 cohorts and each continuous setting uses 500.",
    "Table S8": "The entries are counts out of 500. The two models use different correlations.",
    "Table S9": "Each cell uses 500 cohorts. The gain is Transport minus Spectral in percentage points.",
    "Table S10": "Each null estimate uses 10,000 cohorts. Each opposite-shift average uses 20,000.",
    "Table S11": "All orderings use the same 2,081 participants.",
    "Table S12": "Ranges cover the three couplings for each model. Each cell uses 500 cohorts.",
    "Table S13": "Ranges cover four coupling strengths. Gaussian bandwidths are in mg/dL.",
}

# These are also the sheet names that plots.R uses. Keep machine-readable headers on row 1.
SHEETS = {
    "moderate_shape_summary": "Fig. 1. Moderate glucose alternatives",
    "continuous": "Fig. S3. Five-dimensional Gaussian and cyclic models",
    "binary_growing_power": "Fig. 2. Null and opposite-shift rejection rates",
    "nhanes_cdf_band": "Figs. 3 and S6. Empirical distributions and simultaneous band",
    "kernel_followup_summary": "Figs. S1 and S2. Original glucose contrast",
    "binary": "Figs. S4 and S5. Binary experiment at N = 6,400",
    "nhanes_quantiles": "Fig. S6. Quantile differences in mg/dL",
    "nhanes_overview": "Section 7. Glucose means, bounds and transport certificate",
    "nhanes_crossing_bounds": "Minimum crossing counts and probability bounds",
    "nhanes_kernel": "Full-sample statistic, cutoffs and decisions",
    "nhanes_ordering_summary": "Distribution of scores over random orderings",
    "nhanes_500_orderings": "Each row represents one random ordering of the two lists",
    "glucose_laws": "Observed, pooled and moderate glucose probabilities",
    "glucose_contrasts": "Section S8.5. Kernel distances, scale factors and differences in means",
    "null_size_univariate": "Original null counts for the seven glucose rules",
    "kernel_reference_calibration": "Order statistic 475 of 499 and the maximum over three laws",
    "original_dkw_summary": "Glucose results for the empirical distribution function test",
    "moderate_shape_paired_gain": "Paired changes in rejection probability for the two alternatives",
    "cyclic5_cell_summary": "Paired decisions and cutoffs for the five-dimensional rotation",
    "cyclic5_sample_size_80": "First tested sample size reaching 80% power under rotation",
    "binary_growing_signed_cells": "Growing binary experiment by direction of the shift",
    "block_number_rejection_rates": "Sensitivity to the block count",
    "block_paired_differences": "Paired differences relative to six blocks",
    "kernel-sensitivity-results": "Bandwidth comparisons at both sample sizes",
    "population": "Population Gaussian cutoffs for uniform categories",
    "three_categories": "Optimal, transport and spectral cutoffs for three categories",
    "tail_bounds": "Rational checks on the three-category tail probability",
    "formula_checks": "Count identities, all orderings and coupling feasibility",
}


def write_results(data, path):
    """Write one portable workbook. Plots read its numeric data sheets directly."""
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter as col
    from openpyxl.worksheet.properties import PageSetupProperties
    from openpyxl.worksheet.page import PageMargins
    from openpyxl.workbook.properties import CalcProperties
    from openpyxl.worksheet.hyperlink import Hyperlink
    from openpyxl.worksheet.dimensions import ColumnDimension

    tables = {"Theorem 7 decomposition": theory_table(), **paper_tables(data)}
    if set(data) != set(SHEETS) or set(tables) != set(TITLES):
        raise ValueError(f"Unexpected sheets: {set(data)^set(SHEETS)}")
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    wb.remove(wb.active)
    from openpyxl.writer.theme import theme_xml

    wb.loaded_theme = (
        theme_xml.replace('typeface="Cambria"', 'typeface="Helvetica Neue"')
        .replace('typeface="Calibri"', 'typeface="Helvetica Neue"')
        .encode("utf8")
    )
    wb.calculation = CalcProperties(
        calcMode="autoNoTable", iterate=True, iterateCount=100, iterateDelta=0.001
    )
    wb.properties.title = "Two-sample testing with hidden pairing"
    wb.properties.creator = "Hidden pairing replication"
    font = "Helvetica Neue"
    normal = Font(name=font, size=10, color="182733")
    wb._named_styles["Normal"].font = normal
    head = Font(name=font, size=10, bold=True, color="142E3C")
    link = Font(name=font, size=10, color="075A88", underline="single")
    small = Font(name=font, size=10, italic=True, color="395466")
    titlefont = Font(name=font, size=14, bold=True, color="12354A")
    edge = Border(bottom=Side(style="thin", color="7E9CAA"))
    shade = PatternFill("solid", fgColor="E7F0F2")
    center = Alignment(horizontal="center", vertical="center")
    left = Alignment(horizontal="left", vertical="center")
    right = Alignment(horizontal="right", vertical="center")

    def sheet(name):
        w = wb.create_sheet(name)
        w.sheet_view.showGridLines = False
        w.sheet_format.defaultRowHeight = 14
        w.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
        w.page_setup.orientation = "landscape"
        w.page_setup.fitToWidth = 1
        w.page_setup.fitToHeight = 0
        w.page_margins = PageMargins(
            left=0.25, right=0.25, top=0.25, bottom=0.25, header=0.1, footer=0.1
        )
        return w

    def label(w, row, c, value, f=normal):
        cell = w.cell(row, c, value)
        cell.font = f
        cell.alignment = left
        return cell

    def heading(w, title, end):
        w.column_dimensions["A"].width = 2.83
        label(w, 2, 2, title, titlefont)
        w.row_dimensions[2].height = 23
        for j in range(2, end + 1):
            w.cell(2, j).border = edge
            w.cell(2, j).alignment = left
            w.cell(2, j).font = titlefont
        label(w, 3, 2, w.title, small)

    def internal(cell, name, cellref="A1"):
        cell.hyperlink = Hyperlink(ref=cell.coordinate, location=f"'{name}'!{cellref}")
        cell.font = link

    def header(w, row, start, names):
        for j, key in enumerate(names, start):
            c = label(w, row, j, str(key), head)
            c.fill = shade
            c.alignment = center
        w.row_dimensions[row].height = 14

    overview = sheet("Index")
    heading(overview, "Two-sample testing with hidden pairing", 4)
    overview.sheet_properties.tabColor = "163C57"
    for letter, width in zip("BCD", [40, 104, 15]):
        overview.column_dimensions[letter].width = width
    label(overview, 5, 2, "Main text and supplement", head)
    label(overview, 5, 3, "Choose a sheet to open the table or the numerical data behind a figure.")
    label(overview, 6, 2, "Units", head)
    label(
        overview,
        6,
        3,
        "Rates are proportions unless labelled as percentages. Gains marked pp are percentage points.",
    )
    header(overview, 8, 2, ["Sheet", "Content", "Rows"])
    overview.freeze_panes = "C9"
    overview.print_title_rows = "1:8"
    for row, (name, description) in enumerate({**TITLES, **SHEETS}.items(), 9):
        printed = name in tables
        frame = tables[name] if printed else data[name]
        if frame.empty or frame.columns.duplicated().any():
            raise ValueError(name)
        internal(label(overview, row, 2, name), name, "B2" if printed else "A1")
        label(overview, row, 3, description)
        label(overview, row, 4, len(frame)).alignment = right
        w = sheet(name)
        offset, start = (2, 6) if printed else (1, 1)
        end = offset + len(frame.columns) - 1
        if printed:
            heading(w, description, end)
            internal(label(w, 3, end, "Index"), "Index", "B2")
            label(w, 5, 2, NOTES[name], small)
            w.sheet_properties.tabColor = "315C76" if name.startswith("Table S") and name != "Table S1" else "007770"
        else:
            w.freeze_panes = "B2" if len(frame.columns) > 6 else "A2"
            w.print_title_rows = "1:1"
            w.auto_filter.ref = f"A1:{col(end)}{len(frame)+1}"
        header(w, start, offset, frame.columns)
        for j, key in enumerate(frame.columns, offset):
            series = frame[key]
            numeric = pd.api.types.is_numeric_dtype(series)
            fmt = "General"
            if numeric:
                if pd.api.types.is_integer_dtype(series):
                    fmt = "#,##0"
                elif pd.api.types.is_float_dtype(series):
                    fmt = "0.000000"
                    if printed:
                        fmt = (
                            "0.000"
                            if name in ("Table S2", "Table S3", "Table S11")
                            else "0.00" if name == "Table S9" and "95%" in key else "0.0"
                        )
                        if "rho" in key.lower():
                            fmt = "0.0#"
                    elif name == "glucose_contrasts" and key != "max_margin_error":
                        fmt = "0.000000000"
                    elif name == "tail_bounds" and key in ("lower", "upper"):
                        fmt = "0.0000000000"
                    elif (
                        any(x in key for x in ["error", "gap", "omitted_mass", "width"])
                        and key != "band_half_width"
                    ):
                        fmt = "0.00E+00"
                    elif key in ("exact_lower", "exact_upper", "stored_lower", "stored_upper"):
                        fmt = "0.00000000000000"
                    elif key in ("N", "B", "rho", "theta", "eta", "a", "h", "threshold", "value"):
                        fmt = "0.0#"
            length = max(
                [len(str(key)) + 5, 16 if numeric else 12]
                + [len(v) + 4 for v in series if isinstance(v, str)]
            )
            if key in ("exact_lower", "exact_upper", "stored_lower", "stored_upper"):
                length = max(length, 23)
            w.column_dimensions[col(j)].width = max(length, 22 if printed else 13)
            for i, v in enumerate(series, start + 1):
                if pd.isna(v):
                    continue
                if isinstance(v, np.generic):
                    v = v.item()
                if isinstance(v, float) and not np.isfinite(v):
                    raise ValueError((name, key, i))
                c = w.cell(i, j, v)
                c.font = normal
                c.alignment = (
                    right
                    if numeric
                    or (printed and j > offset and "Method" not in key and key != "Coupling")
                    else left
                )
                if numeric:
                    c.number_format = (
                        "0.00E+00"
                        if (
                            name == "glucose_contrasts"
                            and key == "mean_difference_mg_dL"
                            and abs(v) < 1e-9
                        )
                        else fmt
                    )
        if printed:
            # Keep the single-line description in view even for a three-column table.
            target = max(85, len(NOTES[name]) + 6)
            actual = sum(w.column_dimensions[col(i)].width for i in range(2, end + 1))
            if actual < target:
                for i in range(2, end + 1):
                    w.column_dimensions[col(i)].width += (target - actual) / (end - 1)
        for i in range(start + 1, start + 1 + len(frame)):
            w.row_dimensions[i].height = 14
    for j, name in enumerate(["GLU_I", "OGTT_I"], row + 2):
        c = label(overview, j, 2, name + ".xpt", link)
        c.hyperlink = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/{name}.xpt"
        label(
            overview,
            j,
            3,
            "National Center for Health Statistics, NHANES 2015–2016. "
            + ("Fasting glucose." if name == "GLU_I" else "Oral glucose tolerance test."),
        )
    for ws in wb.worksheets:
        start_blank = ws.max_column + 1
        blank_key = col(start_blank)
        ws.column_dimensions[blank_key] = ColumnDimension(
            ws, index=blank_key, min=start_blank, max=16384, width=13
        )
        for col_spec in ws.column_dimensions.values():
            col_spec.alignment = Alignment(vertical="center")
            col_spec.font = normal
    # Commit the workbook only after reopening and validating every sheet.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        candidate = Path(tmp) / path.name
        wb.save(candidate)
        check = load_workbook(candidate, read_only=True, data_only=True)
        try:
            for key, f in data.items():
                if check[key].max_row != len(f) + 1:
                    raise ValueError(key)
            for key, f in tables.items():
                if check[key].max_row != len(f) + 6:
                    raise ValueError(key)
        finally:
            check.close()
        try:
            candidate.replace(path)
        except PermissionError:
            path = path.with_name(path.stem + time.strftime("-%Y%m%d-%H%M%S") + ".xlsx")
            print("Workbook locked. Saving this run under a new name.", flush=True)
            candidate.replace(path)
    print(f"Saved {path}", flush=True)
    return path


def r_command():
    script = shutil.which("Rscript")
    if script is None and os.name == "nt":
        home = Path(os.getenv("ProgramFiles", "C:/Program Files")) / "R"
        script = next(iter(sorted(home.glob("R-*/bin/Rscript.exe"), reverse=True)), None)
    if not script:
        raise SystemExit(
            "Install R and its readxl package, then run python simulation.py --plots-only."
        )
    return [str(script), "--vanilla", str(ROOT / "plots.R")]


def plot_from_excel(path):
    subprocess.run([*r_command(), str(path), str(path.parent / "figures")], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Number of worker processes",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results.xlsx", help="Workbook to create or read"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--plots-only",
        action="store_true",
        help="Read the existing workbook and draw the nine figures",
    )
    mode.add_argument(
        "--no-plots", action="store_true", help="Create the workbook without starting R"
    )
    args = parser.parse_args()
    path = args.output.resolve()
    if args.workers < 1 or path.suffix.lower() != ".xlsx":
        parser.error("Choose at least one worker and an .xlsx output.")
    if not args.plots_only:
        if not __debug__:
            parser.error("Run Python without -O so that the numerical checks are active.")
        if not args.no_plots:
            subprocess.run([*r_command(), "--check"], check=True)
        print("Running the manuscript experiments from the two survey files.", flush=True)
        data = results_from_scratch(args.workers)
        path = write_results(data, path)
    if not args.no_plots:
        plot_from_excel(path)


if __name__ == "__main__":
    main()
