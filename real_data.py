"""NHANES 2015–16 glucose analysis, reconstructed from the two survey files."""

from pathlib import Path
import numpy as np
import pandas as pd
import transport as tr
import block as bl
from scipy.stats import norm

INPUT = Path(__file__).resolve().parent / "inputs"


def records():
    glu = pd.read_sas(INPUT / "GLU_I.xpt", format="xport")
    ogtt = pd.read_sas(INPUT / "OGTT_I.xpt", format="xport")
    data = (
        glu[["SEQN", "LBXGLU"]]
        .merge(ogtt, on="SEQN", validate="one_to_one")
        .dropna(subset=["LBXGLU", "LBXGLT"])
    )
    cohort = data[(data.GTXDRANK == 1) & data.GTDDR2MN.between(105, 135)].copy()
    if (len(data), len(cohort)) != (2084, 2081):
        raise ValueError("Unexpected NHANES input or inclusion criteria.")
    return cohort


def data_model(frame=None):
    if frame is None:
        frame = records()
    values, ids = np.unique(np.r_[frame.LBXGLU, frame.LBXGLT], return_inverse=True)
    n = len(frame)
    x, y = ids[:n], ids[n:]
    kernel = np.exp(-0.5 * ((values[:, None] - values[None, :]) / 25.0) ** 2)
    return values, x, y, kernel


def run_real_data():
    """Section 7 and S8.15. All operations start from the two XPT files."""
    cohort = records()
    x = cohort.LBXGLU.to_numpy()
    y = cohort.LBXGLT.to_numpy()
    n = len(x)
    b = int(np.floor(n ** (1 / 3)))
    dx = abs(x[:, None] - x)
    dy = abs(y[:, None] - y)
    dxy = abs(x[:, None] - y)
    constants = (
        dx.sum() / (n * (n - 1)),
        dy.sum() / (n * (n - 1)),
        bl.dv(dx),
        bl.dv(dy),
        dxy.sum(axis=1),
        dxy.sum(axis=0),
        dxy.sum(),
    )
    rng = np.random.default_rng(np.random.SeedSequence([2026111501, 3]))
    rows = []
    for rep in range(500):
        px = rng.permutation(n)
        py = rng.permutation(n)
        score = bl.ordered_scores(dx, dy, dxy, b, px, py, constants)
        if rep == 0:
            direct = bl.dense_scores(dx[np.ix_(px, px)], dy[np.ix_(py, py)], dxy[np.ix_(px, py)], b)
            assert all(np.isclose(score[k], direct[k], atol=1e-9, rtol=1e-9) for k in direct)
        rows.append(dict(rep=rep + 1, **score))
    scores = pd.DataFrame(rows)
    del dx, dy, dxy
    results = []
    for method in scores.columns[1:]:
        a = scores[method].to_numpy()
        cut = bl.adjusted_cutoff(b, 1) if method == "Block-adj" else norm.isf(0.05)
        results.append(
            dict(
                method=method,
                initial=float(a[0]),
                median=float(np.median(a)),
                minimum=float(a.min()),
                maximum=float(a.max()),
                cutoff=cut,
                rejections=int(sum(a > cut)),
                orderings=len(a),
            )
        )
    grid = np.union1d(x, y)
    cx, cy = (np.searchsorted(np.sort(v), grid, side="right") for v in (x, y))
    delta = (cy - cx) / n
    half = 2 * np.sqrt(np.log(4 / 0.05) / (2 * n))
    band = pd.DataFrame(
        dict(
            threshold=grid,
            fasting_count=cx,
            postchallenge_count=cy,
            cdf_post_minus_fasting=delta,
            lower=np.maximum(-1, delta - half),
            upper=np.minimum(1, delta + half),
            cdf_fasting=cx / n,
            cdf_postchallenge=cy / n,
        )
    )
    cross = band.set_index("threshold").loc[[84, 115]].reset_index()
    diff = cross.postchallenge_count - cross.fasting_count
    cross["minimum_down_count"] = diff.clip(lower=0)
    cross["minimum_up_count"] = (-diff).clip(lower=0)
    cross["simultaneous_down_lower"] = cross.lower.clip(lower=0)
    cross["simultaneous_up_lower"] = (-cross.upper).clip(lower=0)
    q = np.linspace(0.05, 0.95, 19)
    ux, uy = np.quantile(x, q), np.quantile(y, q)
    quantiles = pd.DataFrame(
        dict(
            probability=q,
            fasting_mg_dL=ux,
            postchallenge_mg_dL=uy,
            difference_mg_dL=uy - ux,
            mean_difference_mg_dL=y.mean() - x.mean(),
        )
    )
    values, ix, iy, K = data_model(cohort)
    counts = np.bincount(np.r_[ix, iy], minlength=len(values))
    cuts = tr.full_thresholds(K, counts, certificate=True, reference_draws=99999)
    cert = cuts["certificate"]
    exact = tr.check_nhanes_costs(values, K, cert)
    spectrum = cuts["spectral_bounds"]
    bracket = tr.gaussian_bracket(spectrum, cert["upper"], cert["lower"])
    envelope = float(spectrum.sum())
    tn = tr.full_statistic(ix, iy, K)
    rows = [
        dict(method=name, T_N=tn, cutoff=cuts[name], reject=bool(tn > cuts[name]))
        for name in ("Full-Strict", "Full-Spectral", "Full-Transport")
    ]
    summary = dict(
        N=n,
        B=b,
        support_size=len(values),
        fasting_mean=x.mean(),
        postchallenge_mean=y.mean(),
        fasting_sd=x.std(ddof=1),
        postchallenge_sd=y.std(ddof=1),
        correlation=np.corrcoef(x, y)[0, 1],
        trace_bound=envelope,
        stored_lower=cert["lower"],
        stored_upper=cert["upper"],
        exact_lower=float(exact["tau_interval"][0]),
        exact_upper=float(exact["tau_interval"][1]),
        excluded=envelope - cert["upper"],
        excluded_fraction=1 - cert["upper"] / envelope,
        cutoff_reduction=1 - cuts["Full-Transport"] / cuts["Full-Spectral"],
        analytic_upper=bracket["upper"],
        band_half_width=half,
        gaussian_draws=cuts["reference_draws"],
        costs_checked=exact["cost_entries"],
    )
    return {
        "nhanes_overview": pd.DataFrame([summary]),
        "nhanes_kernel": pd.DataFrame(rows),
        "nhanes_cdf_band": band,
        "nhanes_quantiles": quantiles,
        "nhanes_crossing_bounds": cross,
        "nhanes_ordering_summary": pd.DataFrame(results),
        "nhanes_500_orderings": scores,
    }
