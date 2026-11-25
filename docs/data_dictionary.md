# Data dictionary

The code reads one file, `analysis_table.parquet`: one row per ED visit, for the study cohort and
the trauma-registration comparator. No data are included in this repository; see the Data
availability statement in the article for access conditions.

Types: *bool*, true/false; *category*, text with the listed values. Empty values are stored as
null.


## Identifiers and cohorts

| Column | Type | Definition |
|---|---|---|
| `patient_id` | int | Patient number, assigned in order of first appearance in the file. Used only to cluster repeat visits by the same patient. The row order of the file is part of the data: the cluster bootstrap draws patients by this number. |
| `period` | category | Study period: `P1` (1 September to 31 October 2022), `P2` (same months of 2023, alert in use), `P3` (same months of 2024, alert in use and two-set blood culture policy in force). |
| `study_cohort` | bool | Visit belongs to the ED cohort analysed in the article. |
| `trauma_comparator` | bool | Visit belongs to the trauma-registration comparator (Supplementary Tables S9 and S10): excluded from the study cohort by the trauma criterion but meeting the other criteria, except the requirement for a complete blood count. |
| `inpatient_cohort` | bool | Admitted from the ED, excluding patients who left against medical advice, absconded or were transferred to another hospital during the hospitalisation. |

## Covariates and subgroups

| Column | Type | Definition |
|---|---|---|
| `age` | float | Age in years. |
| `female` | bool | Female sex. |
| `sofa` | float | SOFA score over six organ systems from the first values recorded in the ED; components that were not measured are scored 0. |
| `leukocytosis` | bool | White blood cell count above the upper limit of the laboratory reference range. |
| `low_exposure_complaint` | bool | Chief complaint category cardiovascular or neurological (Taiwan Triage and Acuity Scale). |
| `admitting_ward` | category | Admitting ward: `surgical` (general, orthopedic, urological, plastic, neurosurgery, thoracic, cardiac surgery, ophthalmology, otolaryngology) or `medical` (all other wards); empty if not admitted. |

## ED outcomes

| Column | Type | Definition |
|---|---|---|
| `bc_obtained` | bool | At least one blood culture set collected in the ED. |
| `bc_sets` | int | Number of blood culture sets collected in the ED. |
| `true_bacteremia` | bool | True bacteremia (CLSI): a recognised pathogen in at least one set, or the same common skin commensal in two or more sets collected within 24 hours. |
| `bc_contamination` | bool | Growth in blood culture without true bacteremia. |
| `iv_antibiotics` | bool | Intravenous antibacterial agent administered in the ED. |
| `watch_reserve` | bool | At least one Watch or Reserve agent (2025 WHO AWaRe list). |
| `two_or_more_classes` | bool | Two or more distinct antibacterial agents (ATC codes). |
| `antibiotics_3h` | bool | Intravenous antibacterial agent of the immediate-administration order category within 3 hours of ED arrival. |
| `antibiotics_6h` | bool | As `antibiotics_3h`, within 6 hours. |
| `ed_death` | bool | Death in the ED. |
| `admitted` | bool | Admitted to the hospital from the ED. |
| `revisit_72h` | bool | Return visit to this ED within 72 hours of ED discharge. |
| `ed_los_h` | float | ED length of stay in hours, from registration to physical departure from the ED. |
| `ed_cost` | float | ED charges in New Taiwan dollars. |

## Inpatient outcomes

| Column | Type | Definition |
|---|---|---|
| `inhospital_death` | bool | In-hospital death, or discharge home in critical condition at the family's request. |
| `icu_admission` | bool | Admission to an adult acute intensive care unit. |
| `hospital_los_d` | float | Hospital length of stay in days; empty if not admitted. |
| `vasopressor` | bool | Continuous vasopressor infusion during the hospitalisation. |
| `vasopressor_h` | float | Total vasopressor hours, overlapping infusions counted once; empty if `vasopressor` is false. |
| `revisit_14d` | bool | ED visit to this hospital within 14 days after hospital discharge. |

## Prediction model

| Column | Type | Definition |
|---|---|---|
| `deployed_result` | bool | The deployed system returned a classification for the visit's complete blood count (Periods 2 and 3; false in Period 1). Supplementary Table S4. |
| `deployed_high_risk` | bool | High-risk classification returned by the deployed system; empty if `deployed_result` is false. |
| `model_result` | bool | A classification is available for the visit: in Period 1 from applying the deployed model and threshold retrospectively to the stored analyser output, in Periods 2 and 3 as returned by the deployed system. Supplementary Tables S15 to S17. |
| `model_high_risk` | bool | High-risk classification; empty if `model_result` is false. |
