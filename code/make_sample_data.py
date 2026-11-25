"""Generates a synthetic sample of the analysis table, for running the code without the study data.

Every value is drawn at random from fixed, made-up distributions. No value is taken or derived
from patient records, and results computed from this file have no clinical meaning.

Usage: python code/make_sample_data.py [output path]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_STUDY, N_TRAUMA = 2200, 800
SEED = 1


def make(seed=SEED):
    rng = np.random.default_rng(seed)
    n = N_STUDY + N_TRAUMA
    yes = lambda p, size=n: rng.random(size) < p  # noqa: E731

    study = np.arange(n) < N_STUDY
    period = rng.choice(["P1", "P2", "P3"], n)
    p3 = period == "P3"

    leuko = study & yes(0.4)
    linked = yes(0.99)
    high = np.where(linked, yes(np.where(leuko, 0.35, 0.05)), False)
    deployed = linked & (period != "P1")

    bc = yes(np.where(study, np.where(high, 0.8, np.where(p3, 0.25, 0.35)), 0.05))
    bc_sets = np.where(bc, np.where(p3, rng.choice([1, 2, 3], n, p=[0.05, 0.9, 0.05]),
                                    rng.choice([1, 2, 3], n, p=[0.6, 0.35, 0.05])), 0)
    bacteremia = bc & yes(np.where(high, 0.3, np.where(p3, 0.14, 0.1)))
    contamination = bc & ~bacteremia & yes(0.05)
    abx = yes(np.where(study, np.where(high, 0.8, 0.35), 0.1))
    abx_3h = abx & yes(np.where(period == "P1", 0.6, 0.7))
    abx_6h = abx_3h | (abx & yes(0.5))
    ed_death = yes(0.02)
    admitted = ~ed_death & yes(np.where(study, np.where(high, 0.7, 0.35), 0.25))
    inpatient = admitted & yes(0.95)
    ward = np.where(admitted, np.where(yes(np.where(study, 0.25, 0.85)), "surgical", "medical"),
                    None)
    died = inpatient & yes(np.where(high, 0.15, 0.08))
    vaso = inpatient & yes(0.12)

    t = pd.DataFrame({
        "patient_id": rng.integers(0, int(n * 0.93), n),
        "period": period,
        "study_cohort": study,
        "trauma_comparator": ~study,
        "inpatient_cohort": inpatient,
        "age": rng.uniform(18, 95, n).round(),
        "female": yes(0.55),
        "sofa": rng.poisson(1.5, n).astype(float),
        "leukocytosis": leuko,
        "low_exposure_complaint": yes(0.3),
        "admitting_ward": pd.array(ward, dtype="string"),
        "bc_obtained": bc,
        "bc_sets": bc_sets,
        "true_bacteremia": bacteremia,
        "bc_contamination": contamination,
        "iv_antibiotics": abx,
        "watch_reserve": abx & yes(0.8),
        "two_or_more_classes": abx & yes(0.2),
        "antibiotics_3h": abx_3h,
        "antibiotics_6h": abx_6h,
        "ed_death": ed_death,
        "admitted": admitted,
        "revisit_72h": ~admitted & ~ed_death & yes(0.06),
        "ed_los_h": np.round(rng.lognormal(np.where(admitted, 2.8, 1.0), 0.7), 2),
        "ed_cost": np.round(rng.lognormal(8.8, 0.6, n)),
        "inhospital_death": died,
        "icu_admission": inpatient & yes(0.15),
        "hospital_los_d": np.where(admitted, np.round(rng.lognormal(1.9, 0.6, n)), np.nan),
        "vasopressor": vaso,
        "vasopressor_h": np.where(vaso, np.round(rng.lognormal(3.8, 0.8, n), 1), np.nan),
        "revisit_14d": inpatient & ~died & yes(0.12),
        "deployed_result": deployed,
        "deployed_high_risk": pd.array(np.where(deployed, high, None), dtype="boolean"),
        "model_result": linked,
        "model_high_risk": pd.array(np.where(linked, high, None), dtype="boolean"),
    })
    t["patient_id"] = pd.factorize(t["patient_id"])[0]
    return t


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("sample_data/analysis_table.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    make().to_parquet(out, index=False)
    print(f"synthetic sample, {N_STUDY + N_TRAUMA} rows -> {out}")
