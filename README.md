# iSEPS 2.0: statistical analysis code and source data

Statistical analysis code and aggregate source data for the article:

> Disentangling the effects of a machine-learning bacteremia alert and a mandatory two-set
> blood-culture policy on emergency and downstream hospital outcomes: a three-period natural
> experiment.

## Contents

```
code/
    analysis.py                    Outcome definitions and statistical methods
    run_all.py                     Computes every table and writes it as a CSV file
    make_sample_data.py            Generates the synthetic sample data
docs/
    data_dictionary.md             Columns of the analysis table
sample_data/
    analysis_table.parquet         Synthetic sample data (not study data; see below)
source_data/
    Source_Data.xlsx               Aggregate values behind Fig. 3 and Tables 2 and 3
```

## Sample data

`sample_data/analysis_table.parquet` is **synthetic and is not the study data**. Its 3,000 rows
were generated at random by `code/make_sample_data.py` from fixed, made-up distributions; no value
was taken or derived from patient records. It has the same columns and types as the study's
analysis table, so the code can be run from start to finish:

```bash
pip install -r requirements.txt
python code/run_all.py sample_data/analysis_table.parquet output
```

This takes about two minutes. The numbers it produces have no clinical meaning and do not
reproduce the results in the article.

## Methods and code

| Method | Function in `analysis.py` |
|---|---|
| Chi-square and Kruskal-Wallis tests; Wilson and median confidence intervals | `describe`, `wilson_ci`, `median_ci` |
| Logistic regression and median (quantile) regression, adjusted for age, sex and SOFA score | `fit_contrasts`, `adjusted` |
| Benjamini-Hochberg q values | `bh_q`, `add_q` |
| Patient-clustered standard errors; patient-level cluster bootstrap | `cluster_logit`, `cluster_bootstrap` |
| Change in ED length of stay between groups (period-by-group median regression) | `change_p3_vs_p2` |
| Difference-in-differences (period-by-cohort interaction) | `did` |

## Running the code

Reproducing the article's results requires the patient-level analysis table, which is not
included (see the Data availability statement in the article). With approved access to it, using
Python 3.10:

```bash
pip install -r requirements.txt
python code/run_all.py path/to/analysis_table.parquet path/to/output
```

A full run takes about 10 minutes, most of it the cluster bootstrap. Median regression uses the
statsmodels default iteration limit, which some bootstrap resamples reach; warnings are not
displayed. Raising the limit leaves every reported estimate unchanged and changes some bootstrap P
and q values in Supplementary Tables S13 and S14 only in the third significant digit.

## Output

One CSV file per table. Estimates are odds ratios for binary outcomes and differences in
conditional medians for continuous outcomes; proportions are in percent.

| File | Article |
|---|---|
| `table2.csv` | Table 2 |
| `table3.csv` | Table 3, Fig. 3 (binary outcomes other than death in the ED), Supplementary Table S5 (main analysis) |
| `s4_model_performance.csv` | Supplementary Table S4 |
| `s6_sofa2_outcomes.csv` | Supplementary Table S6 |
| `s7_sofa2_adjusted.csv` | Supplementary Table S7, Supplementary Table S5 (subgroup) |
| `s8_complaint_groups.csv` | Supplementary Table S8 |
| `s9_admitting_ward.csv` | Supplementary Table S9 |
| `s10_difference_in_differences.csv` | Supplementary Table S10 |
| `s11_leukocytosis_adjusted.csv` | Supplementary Tables S11 and S12 |
| `s13_repeat_visits.csv` | Supplementary Tables S13 and S14 |
| `s15_posthoc_outcomes.csv` | Supplementary Table S15 |
| `s16_posthoc_adjusted.csv` | Supplementary Tables S16 and S17 |

The `q` column holds Benjamini-Hochberg q values. For Tables 3 and S7 they are computed over the
main analysis and the SOFA subgroup together, excluding the two primary comparisons (`primary`);
Supplementary Tables S11 and S13 repeat this within their own models, and the post hoc analysis
forms a separate family.

## Not included

- **Patient-level data.** The study was approved on the basis of de-identified data with a waiver
  of informed consent, and personal data protection law applies.
- **Data preparation.** Extraction from the hospital information systems, linkage and cohort
  construction are not included; the code starts from the analysis table.
- **The prediction model.** The deployed random forest model is part of a clinical system in use
  at the hospital. Its development is described in Chang, Y.-H. et al., *J. Microbiol. Immunol.
  Infect.* 56, 782–792 (2023).

## Citation

If you use this code, please cite the article and the repository:

- [Author list]. Disentangling the effects of a machine-learning bacteremia alert and a mandatory
  two-set blood-culture policy on emergency and downstream hospital outcomes: a three-period
  natural experiment. Manuscript under review.
- Chang Y-H. ai-alert-culture-policy-ed. GitHub, 2026.
  https://github.com/YuHsin-Chang/ai-alert-culture-policy-ed. Zenodo, [DOI].

## License

This project is licensed under the Apache License 2.0. See the `LICENSE` file for details.

## Contact

- Author: Dr. Yuhsin Chang
- Email: [jaller251@gmail.com](mailto:jaller251@gmail.com)
