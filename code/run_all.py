"""Computes the numbers in Tables 2 and 3, Fig. 3 and Supplementary Tables S4-S17.

Usage: python code/run_all.py [path/to/analysis_table.parquet] [output folder]
Each table is written as a CSV file; see README.md for the files and their columns.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import analysis as a

PATIENTS = {"discharged": "Discharged", "admitted": "Admitted"}


def table2(d, cohort, outcomes):
    pops = a.populations(d, cohort)
    rows = []
    for section, name, column, kind, pop in outcomes:
        cells, p = a.describe(d, pops[pop], column, kind)
        rows += [{"section": section, "outcome": name, "population": pop, **c, "p": p}
                 for c in cells]
    return pd.DataFrame(rows)


def table2_outcomes():
    out = list(a.OUTCOMES)
    out.insert(3, a.TRUE_BACTEREMIA_PER_VISIT)
    return out


def s4_model_performance(d):
    """Model performance in routine use, Periods 2 and 3."""
    rows = []
    cohort = d["study_cohort"] & d["period"].isin(["P2", "P3"])
    for p in ["P2", "P3"]:
        v = d[cohort & d["period"].eq(p)]
        linked = v[v["deployed_result"]]
        flagged = linked["deployed_high_risk"].fillna(False).astype(bool)
        cultured = flagged & linked["bc_obtained"]
        measures = [
            ("Model execution failure", int((~v["deployed_result"]).sum()), len(v)),
            ("Flagged as high risk", int(flagged.sum()), len(linked)),
            ("Flagged patients cultured", int(cultured.sum()), int(flagged.sum())),
            ("True bacteremia among flagged and cultured",
             int((cultured & linked["true_bacteremia"]).sum()), int(cultured.sum())),
            ("True bacteremia among all cultured", int(v.loc[v["bc_obtained"],
                                                             "true_bacteremia"].sum()),
             int(v["bc_obtained"].sum())),
        ]
        for name, k, n in measures:
            lo, hi = a.wilson_ci(k, n)
            rows.append({"measure": name, "period": p, "events": k, "n": n,
                         "estimate": 100 * k / n, "ci_low": 100 * lo, "ci_high": 100 * hi})
    df = pd.DataFrame(rows)
    p = {m: a.chi_square_p(g["events"].tolist(), g["n"].tolist(), correction=False)
         for m, g in df.groupby("measure", sort=False)}
    return df.assign(p=df["measure"].map(p))


def s8_complaint_groups(d, study):
    low = d["low_exposure_complaint"]
    rows = []
    for who, patients in (("discharged", ~d["admitted"]), ("admitted", d["inpatient_cohort"])):
        groups = {"Lower-exposure complaints": study & patients & low,
                  "All other complaints": study & patients & ~low}
        test = a.change_p3_vs_p2(d, *groups.values())
        adj = a.change_p3_vs_p2(d, *groups.values(), covariates=a.COVARIATES)
        for (name, mask), key, sel in zip(groups.items(), ("a", "b"), (low, ~low)):
            row = {"patients": PATIENTS[who], "group": name}
            for p in a.PERIODS:
                per = d["period"].eq(p)
                row[f"bc_rate_{p}"] = 100 * d.loc[study & sel & per, "bc_obtained"].mean()
                row[f"median_{p}"] = d.loc[mask & per, "ed_los_h"].median()
            rows.append(_change(row, test[key], adj[key]))
        rows.append(_change({"patients": PATIENTS[who],
                             "group": "Difference, all other minus lower-exposure"},
                            test["difference"], adj["difference"]))
    return pd.DataFrame(rows)


def s9_admitting_ward(d, study, trauma):
    adm = d["inpatient_cohort"]
    rows = []
    for ward in ("medical", "surgical"):
        w = d["admitting_ward"].eq(ward).fillna(False)
        groups = {"Trauma registrations": trauma & adm & w, "Study cohort": study & adm & w}
        test = a.change_p3_vs_p2(d, *groups.values())
        adj = a.change_p3_vs_p2(d, *groups.values(), covariates=a.COVARIATES)
        for (name, mask), key in zip(reversed(groups.items()), ("b", "a")):
            row = {"ward": ward, "cohort": name}
            for p in a.PERIODS:
                v = d.loc[mask & d["period"].eq(p), "ed_los_h"]
                row[f"n_{p}"], row[f"median_{p}"] = len(v), v.median()
            rows.append(_change(row, test[key], adj[key]))
        rows.append(_change({"ward": ward,
                             "cohort": "Difference, study cohort minus trauma registrations"},
                            test["difference"], adj["difference"]))
    return pd.DataFrame(rows)


def _change(row, unadjusted, adjusted):
    for tag, v in (("", unadjusted), ("adjusted_", adjusted)):
        row.update(zip([f"{tag}change", f"{tag}ci_low", f"{tag}ci_high", f"{tag}p"], v))
    return row


S10_OUTCOMES = [
    ("Blood culture obtained", "bc_obtained", "binary", "all"),
    ("ED LOS, h (admitted)", "ed_los_h", "continuous", "admitted"),
    ("ED LOS, h (discharged)", "ed_los_h", "continuous", "discharged"),
    ("Hospital admission", "admitted", "binary", "all"),
    ("ED cost, NTD", "ed_cost", "continuous", "all"),
    ("ED revisit within 72 h", "revisit_72h", "binary", "discharged_alive"),
]


def s10_difference_in_differences(d, study, trauma):
    ps, pt = a.populations(d, study), a.populations(d, trauma)
    rows = []
    for name, column, kind, pop in S10_OUTCOMES:
        fits = {"study": a.fit_contrasts(a.design(d, ps[pop], column), kind),
                "comparator": a.fit_contrasts(a.design(d, pt[pop], column), kind),
                "difference-in-differences": a.did(d, ps[pop], pt[pop], column, kind)}
        for c in ("P2 vs P1", "P3 vs P2"):
            for est_type, f in fits.items():
                rows.append({"outcome": name, "n_study": int(ps[pop].sum()),
                             "n_comparator": int(pt[pop].sum()), "contrast": c,
                             "estimate_type": est_type,
                             **dict(zip(["estimate", "ci_low", "ci_high", "p"], f[c]))})
    return pd.DataFrame(rows)


POSTHOC_OUTCOMES = ["Blood culture obtained", "True bacteremia per cultured patient",
                    "Intravenous antibiotics", "Watch or Reserve agent",
                    "Two or more antibiotic classes", "Antibiotics within 3 h",
                    "Hospital admission", "ED revisit within 72 h", "ED cost, NTD",
                    "In-hospital death", "ICU admission"]


def posthoc(d, study):
    """Patients with leukocytosis, by model classification (S15-S17)."""
    outcomes = [o for o in a.OUTCOMES if o[1] in POSTHOC_OUTCOMES]
    base = study & d["model_result"] & d["leukocytosis"]
    groups = {"low risk": base & ~d["model_high_risk"].fillna(True).astype(bool),
              "high risk": base & d["model_high_risk"].fillna(False).astype(bool)}
    desc, est = [], []
    for name, mask in groups.items():
        desc.append(table2(d, mask, outcomes).assign(group=name))
        e = a.adjusted(d, mask, outcomes=outcomes).assign(group=name)
        bad = e["type"].eq("binary") & ~(np.isfinite(e["ci_low"]) & np.isfinite(e["ci_high"])
                                         & e["estimate"].between(1e-3, 1e3, inclusive="neither"))
        e.loc[bad, ["estimate", "ci_low", "ci_high", "p"]] = np.nan
        est.append(e)
    desc, est = pd.concat(desc, ignore_index=True), pd.concat(est, ignore_index=True)
    return desc.drop(columns="p"), est.assign(q=a.bh_q(est["p"]))


def main(src, out):
    out.mkdir(parents=True, exist_ok=True)
    d = a.load(src)
    study, trauma = d["study_cohort"], d["trauma_comparator"]
    sofa2 = study & d["sofa"].ge(2)

    def write(name, df):
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}.csv  {len(df)} rows", flush=True)

    write("table2", table2(d, study, table2_outcomes()))
    t3, s7 = a.add_q(a.adjusted(d, study), a.adjusted(d, sofa2))
    write("table3", t3)
    write("s4_model_performance", s4_model_performance(d))
    write("s6_sofa2_outcomes", table2(d, sofa2, a.OUTCOMES).drop(columns="p"))
    write("s7_sofa2_adjusted", s7)
    write("s8_complaint_groups", s8_complaint_groups(d, study))
    write("s9_admitting_ward", s9_admitting_ward(d, study, trauma))
    write("s10_difference_in_differences", s10_difference_in_differences(d, study, trauma))
    leuko = a.COVARIATES + ["leukocytosis"]
    s11, _ = a.add_q(a.adjusted(d, study, leuko), a.adjusted(d, sofa2, leuko))
    write("s11_leukocytosis_adjusted", s11)
    s13, _ = a.add_q(a.repeat_visits(d, study), a.repeat_visits(d, sofa2))
    write("s13_repeat_visits", s13)
    s15, s16 = posthoc(d, study)
    write("s15_posthoc_outcomes", s15)
    write("s16_posthoc_adjusted", s16)


if __name__ == "__main__":
    args = sys.argv[1:]
    main(Path(args[0]) if args else Path("data/analysis_table.parquet"),
         Path(args[1]) if len(args) > 1 else Path("output"))
