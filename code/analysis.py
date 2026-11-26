"""Outcome definitions and statistical methods.

All functions take the analysis table (one row per ED visit; see docs/data_dictionary.md).
"""
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.formula.api import logit, quantreg

warnings.simplefilter("ignore")

PERIODS = ["P1", "P2", "P3"]
COVARIATES = ["age", "female", "sofa"]
CONTRASTS = ["P2 vs P1", "P3 vs P2", "P3 vs P1"]

# (section, outcome, column, type, population)
OUTCOMES = [
    ("ED", "Blood culture obtained", "bc_obtained", "binary", "all"),
    ("ED", "Two blood culture sets", "two_sets", "binary", "cultured"),
    ("ED", "True bacteremia per cultured patient", "true_bacteremia", "binary", "cultured"),
    ("ED", "BC contamination", "bc_contamination", "binary", "cultured"),
    ("ED", "Intravenous antibiotics", "iv_antibiotics", "binary", "all"),
    ("ED", "Antibiotics within 3 h", "antibiotics_3h", "binary", "antibiotics"),
    ("ED", "Antibiotics within 6 h", "antibiotics_6h", "binary", "antibiotics"),
    ("ED", "Watch or Reserve agent", "watch_reserve", "binary", "antibiotics"),
    ("ED", "Two or more antibiotic classes", "two_or_more_classes", "binary", "antibiotics"),
    ("ED", "Death in the ED", "ed_death", "binary", "all"),
    ("ED", "Hospital admission", "admitted", "binary", "all"),
    ("ED", "ED revisit within 72 h", "revisit_72h", "binary", "discharged_alive"),
    ("ED", "ED LOS, h (admitted)", "ed_los_h", "continuous", "admitted"),
    ("ED", "ED LOS, h (discharged)", "ed_los_h", "continuous", "discharged"),
    ("ED", "ED cost, NTD", "ed_cost", "continuous", "all"),
    ("Inpatient", "In-hospital death", "inhospital_death", "binary", "admitted"),
    ("Inpatient", "ICU admission", "icu_admission", "binary", "admitted"),
    ("Inpatient", "Hospital LOS, days", "hospital_los_d", "continuous", "admitted"),
    ("Inpatient", "Vasopressor use", "vasopressor", "binary", "admitted"),
    ("Inpatient", "Vasopressor duration, h", "vasopressor_h", "continuous", "vasopressors"),
    ("Inpatient", "ED revisit within 14 d", "revisit_14d", "binary", "discharged_alive_hospital"),
]
TRUE_BACTEREMIA_PER_VISIT = ("ED", "True bacteremia per ED visit", "true_bacteremia",
                             "binary", "all")
PRIMARY = {("Antibiotics within 3 h", "P2 vs P1"),
           ("True bacteremia per cultured patient", "P3 vs P2")}


def load(path):
    d = pd.read_parquet(path)
    d["two_sets"] = d["bc_sets"].eq(2)
    return d


def populations(d, cohort):
    """Denominators within a cohort (a boolean mask)."""
    adm = cohort & d["inpatient_cohort"]
    return {
        "all": cohort,
        "cultured": cohort & d["bc_obtained"],
        "antibiotics": cohort & d["iv_antibiotics"],
        "discharged": cohort & ~d["admitted"],
        "discharged_alive": cohort & ~d["admitted"] & ~d["ed_death"],
        "admitted": adm,
        "vasopressors": adm & d["vasopressor"],
        "discharged_alive_hospital": adm & ~d["inhospital_death"],
    }


# ---------------------------------------------------------------- descriptive

def wilson_ci(k, n, alpha=0.05):
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def median_ci(values, alpha=0.05):
    """Distribution-free confidence interval for the median (order statistics)."""
    a = np.sort(np.asarray(values, float))
    n = len(a)
    lo = int(stats.binom.ppf(alpha / 2, n, 0.5))
    hi = int(stats.binom.isf(alpha / 2, n, 0.5))
    return float(a[max(0, min(lo, n - 1))]), float(a[max(0, min(hi, n - 1))])


def chi_square_p(events, totals, correction=True):
    table = np.array([events, [n - e for e, n in zip(events, totals)]])
    if (table.sum(axis=0) == 0).any():
        return np.nan
    try:
        return stats.chi2_contingency(table, correction=correction)[1]
    except ValueError:  # no events (or no non-events) in any period
        return np.nan


def describe(d, mask, column, kind):
    """One row per period; for binary outcomes also the chi-square P, otherwise Kruskal-Wallis."""
    rows, groups = [], []
    for p in PERIODS:
        sel = mask & d["period"].eq(p)
        if kind == "binary":
            n, k = int(sel.sum()), int(d.loc[sel, column].sum())
            lo, hi = wilson_ci(k, n) if n else (np.nan, np.nan)
            rows.append({"period": p, "n": n, "events": k, "estimate": 100 * k / n,
                         "ci_low": 100 * lo, "ci_high": 100 * hi})
            groups.append((k, n))
        else:
            v = d.loc[sel, column].dropna().to_numpy(float)
            lo, hi = median_ci(v)
            rows.append({"period": p, "n": len(v), "estimate": np.median(v),
                         "q1": np.percentile(v, 25), "q3": np.percentile(v, 75),
                         "ci_low": lo, "ci_high": hi})
            groups.append(v)
    if kind == "binary":
        keep = [g for g in groups if g[1] > 0]
        p = chi_square_p([k for k, _ in keep], [n for _, n in keep])
    else:
        p = stats.kruskal(*[g for g in groups if len(g)])[1]
    return rows, p


# --------------------------------------------------------------------- models

def design(d, mask, column, covariates=COVARIATES):
    x = d.loc[mask, ["period"] + list(covariates)].astype({c: float for c in covariates})
    x["y"] = d.loc[mask, column].astype(float)
    x["p_lin"] = x["period"].map({p: i for i, p in enumerate(PERIODS)})
    return x.dropna()


def _rhs(covariates):
    return "".join(f" + {c}" for c in covariates)


def _term(result, period):
    return next(k for k in result.params.index if k.endswith(f"[T.{period}]"))


def _pull(result, key, ratio):
    lo, hi = result.conf_int().loc[key]
    b, p = result.params[key], result.pvalues[key]
    return (np.exp(b), np.exp(lo), np.exp(hi), p) if ratio else (b, lo, hi, p)


def fit_contrasts(x, kind, covariates=COVARIATES, fit_kw=None):
    """Logistic (binary) or median regression (continuous) with period as a three-level factor.

    Returns {contrast: (estimate, ci_low, ci_high, p)}; odds ratios for binary outcomes,
    differences in conditional medians for continuous outcomes.
    """
    ratio = kind == "binary"
    model = logit if ratio else quantreg
    kw = fit_kw or ({"disp": 0} if ratio else {"q": 0.5})
    out = dict.fromkeys(CONTRASTS, (np.nan,) * 4)
    for ref, targets in (("P1", ("P2", "P3")), ("P2", ("P3",))):
        try:
            r = model(f'y ~ C(period, Treatment("{ref}")){_rhs(covariates)}', data=x).fit(**kw)
            for t in targets:
                out[f"{t} vs {ref}"] = _pull(r, _term(r, t), ratio)
        except Exception:
            pass
    return out


def adjusted(d, cohort, covariates=COVARIATES, outcomes=OUTCOMES):
    """Adjusted between-period contrasts for every outcome within a cohort."""
    pops = populations(d, cohort)
    rows = []
    for section, name, column, kind, pop in outcomes:
        x = design(d, pops[pop], column, covariates)
        res = fit_contrasts(x, kind, covariates)
        for c in CONTRASTS:
            est, lo, hi, p = res[c]
            rows.append({"section": section, "outcome": name, "population": pop,
                         "type": kind, "contrast": c, "n": len(x),
                         "events": int(x["y"].sum()) if kind == "binary" else np.nan,
                         "estimate": est, "ci_low": lo, "ci_high": hi, "p": p})
    return pd.DataFrame(rows)


def bh_q(p):
    """Benjamini-Hochberg q values; missing P values stay missing."""
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    n = int(ok.sum())
    order = np.argsort(p[ok], kind="mergesort")
    adj = p[ok][order] * n / np.arange(1, n + 1)
    adj = np.minimum(np.minimum.accumulate(adj[::-1])[::-1], 1.0)
    back = np.empty(n)
    back[order] = adj
    q[ok] = back
    return q


def add_q(main, subgroup):
    """q values for the pre-designated family: the main analysis and the SOFA >= 2
    subgroup together, excluding the two primary comparisons of the main analysis."""
    fam = pd.concat([main.assign(analysis="main"), subgroup.assign(analysis="subgroup")],
                    ignore_index=True)
    fam["primary"] = [a == "main" and (o, c) in PRIMARY
                      for a, o, c in zip(fam["analysis"], fam["outcome"], fam["contrast"])]
    fam["q"] = np.nan
    sec = ~fam["primary"]
    fam.loc[sec, "q"] = bh_q(fam.loc[sec, "p"])
    return (fam[fam["analysis"].eq("main")].drop(columns="analysis").reset_index(drop=True),
            fam[fam["analysis"].eq("subgroup")].drop(columns="analysis").reset_index(drop=True))


# ------------------------------------------------- repeat visits (eTables 13, 14)

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 20260925


def cluster_logit(x):
    kw = {"disp": 0, "cov_type": "cluster", "cov_kwds": {"groups": x["cluster"].to_numpy()}}
    return fit_contrasts(x, "binary", fit_kw=kw)


def _median_regression_draw(x, rows_by_cluster, seed):
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(rows_by_cluster), len(rows_by_cluster))
    s = x.iloc[np.concatenate([rows_by_cluster[i] for i in pick])].reset_index(drop=True)
    try:
        trend = quantreg(f"y ~ p_lin{_rhs(COVARIATES)}", data=s).fit(q=0.5).params["p_lin"]
        r = quantreg(f'y ~ C(period, Treatment("P1")){_rhs(COVARIATES)}', data=s).fit(q=0.5)
        b2, b3 = r.params[_term(r, "P2")], r.params[_term(r, "P3")]
        return trend, b2, b3 - b2, b3
    except Exception:
        return (np.nan,) * 4


def cluster_bootstrap(x, estimates):
    """Patient-level cluster bootstrap for median regression: percentile interval and a
    P value from the bootstrap standard error."""
    from joblib import Parallel, delayed
    rows_by_cluster = [np.asarray(v) for v in x.groupby("cluster").indices.values()]
    seeds = np.random.SeedSequence(BOOTSTRAP_SEED).generate_state(BOOTSTRAP_RESAMPLES)
    draws = Parallel(n_jobs=-1)(delayed(_median_regression_draw)(x, rows_by_cluster, int(s))
                                for s in seeds)
    draws = pd.DataFrame(draws, columns=["trend"] + CONTRASTS).dropna()
    out = {}
    for c in CONTRASTS:
        v = draws[c].to_numpy()
        se = v.std(ddof=1)
        out[c] = (estimates[c], np.percentile(v, 2.5), np.percentile(v, 97.5),
                  2 * stats.norm.sf(abs(estimates[c] / se)))
    return out


def repeat_visits(d, cohort):
    """Table 3 models accounting for repeat visits by the same patient."""
    pops = populations(d, cohort)
    main = adjusted(d, cohort).set_index(["outcome", "contrast"])
    rows = []
    for section, name, column, kind, pop in OUTCOMES:
        x = design(d, pops[pop], column)
        x["cluster"] = pd.factorize(d.loc[x.index, "patient_id"])[0]
        if kind == "binary":
            res = cluster_logit(x)
        else:
            res = cluster_bootstrap(x, {c: main.loc[(name, c), "estimate"] for c in CONTRASTS})
        for c in CONTRASTS:
            est, lo, hi, p = res[c]
            rows.append({"section": section, "outcome": name, "contrast": c,
                         "method": "cluster-robust SE" if kind == "binary"
                         else "cluster bootstrap", "n": len(x), "estimate": est,
                         "ci_low": lo, "ci_high": hi, "p": p})
    return pd.DataFrame(rows)


# ---------------------------------------------- change between two groups (eTables 8, 9)

def change_p3_vs_p2(d, group_a, group_b, covariates=()):
    """Median regression of ED LOS on period x group, Period 2 as reference.

    Returns the Period 3 vs Period 2 change in each group and the difference (b minus a).
    """
    mask = group_a | group_b
    x = design(d, mask, "ed_los_h", covariates)
    x["b"] = group_b.loc[x.index].astype(int)
    f = f'y ~ C(period, Treatment("P2")) * b{_rhs(covariates)}'
    out = {}
    r = quantreg(f, data=x).fit(q=0.5)
    main_key = next(k for k in r.params.index if ":" not in k and k.endswith("[T.P3]"))
    out["a"] = _pull(r, main_key, False)
    out["difference"] = _pull(r, next(k for k in r.params.index
                                     if k.endswith("[T.P3]:b")), False)
    x["b"] = 1 - x["b"]
    r = quantreg(f, data=x).fit(q=0.5)
    out["b"] = _pull(r, main_key, False)
    return out


# ------------------------------------------------- difference-in-differences (eTable 10)

def did(d, study, comparator, column, kind):
    """Period-by-cohort interaction; odds ratio (binary) or difference in medians."""
    x = design(d, study | comparator, column)
    x["study"] = study.loc[x.index].astype(int)
    ratio = kind == "binary"
    model, kw = (logit, {"disp": 0}) if ratio else (quantreg, {"q": 0.5})
    out = {}
    for ref, targets in (("P1", ("P2", "P3")), ("P2", ("P3",))):
        r = model(f'y ~ C(period, Treatment("{ref}")) * study{_rhs(COVARIATES)}',
                  data=x).fit(**kw)
        for t in targets:
            key = next(k for k in r.params.index if k.endswith(f"[T.{t}]:study"))
            out[f"{t} vs {ref}"] = _pull(r, key, ratio)
    return out
