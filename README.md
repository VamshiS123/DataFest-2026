# DataFest-2026 — Chest Pain Care Pathways

An end-to-end analysis of what happens to patients **after** they present with chest pain, built for the **2026 ASA DataFest** using a large Kansas electronic health record (EHR) extract. The project builds a clean, audit-friendly patient cohort from raw EHR tables, then uses clustering and machine learning to study **who does and does not receive follow-up cardiac care** — and how geography and social factors relate to that gap.

## What this project does

Starting from ~7.7M encounters and ~948K patients, the pipeline:

1. **Identifies a cohort** of ~21,500 patients whose *first* qualifying encounter has a primary chest-pain diagnosis (ICD-10 `R07`), within a censored study window.
2. **Enriches each patient** with demographics, geography (census block group, ZCTA, county, a rural proxy), prior 180-day utilization, 90-day follow-up events, 90-day cardiac outcomes, and social-determinants-of-health (SDOH) screening.
3. **Models the follow-up gap** — using the assembled 110-column analysis table to cluster patients and predict whether they receive any follow-up care, with a focus on separating *clinical need* from *care received*.

The guiding question: **among people who show up with chest pain, who falls through the cracks on follow-up — and is that explained by clinical need, or by where they live and their social circumstances?**

## Repository structure

```
DataFest-2026/
├── build_cohort/          # Cohort dataset builder (phased pipeline A→G)
│   ├── build_cohort_dataset.py
│   ├── cohort_config.py       # Censor dates, ICD/keyword lists, paths, thresholds
│   ├── pathway_90d.py         # 90-day care-pathway labeling
│   ├── geo_normalize.py       # GEOID / block-group normalization
│   ├── gen_ks_bg_zcta.py      # Kansas block-group → 2020 ZCTA lookup
│   ├── phase_g_assemble.py    # Final assembly of the 110-column table
│   ├── column_order.py        # Canonical column order
│   ├── resources/             # ks_geoid12_zcta20.parquet lookup
│   └── README.md              # Detailed, phase-by-phase data dictionary
├── data/
│   ├── cohort_analysis_dataset.csv / .parquet   # Main analysis table (21,482 × 110)
│   ├── cohort_with_county_context.csv           # Same cohort + county context (modeling input)
│   └── chest_pain_triage_funnel_cleaned.csv
├── k-means/               # Clustering & ML modeling
│   ├── kmeans.py, gmm.py, finalclustering.py, finalfinalclustering.py
│   ├── randomforest.py    # Random forest (leakage-controlled feature set)
│   └── quadrant.py        # Clinical-need vs. care-received quadrant analysis
├── graphs/                # Visualizations
│   ├── SLR.py             # Single/simple regression views
│   ├── viz1_sankey.html   # Sankey of care pathways
│   └── Screenshot ....jpg
├── feature_importances.csv        # Random-forest feature importances
├── svm_clusters.csv, patient_data_predicted.csv, svm_vs_actual*.png
└── README.md
```

## The dataset

The core deliverable of `build_cohort/` is **`cohort_analysis_dataset`** — one row per cohort patient (21,482 rows), 110 columns organized into groups:

| Group | Contents |
| --- | --- |
| A–D | Index encounter, diagnosis, department/provider, patient demographics & geography |
| E | Prior 180-day utilization (ED visits, cardiology visits, prior cardiac/HTN/diabetes/COPD/anxiety diagnoses) |
| F | 90-day follow-up events (cardiology visit, stress test, cath, ED revisit, admissions) + care-pathway labels |
| G | 90-day outcomes (received cardiac workup, cardiac dx, MI, mortality flag) |
| H | SDOH screening within ±90 days (asked / positive across ~11 domains) |
| I | Data-quality flags (missing sex, census, department, censor sanity checks) |

The cohort builder runs in ordered **phases (A → B → C → E → F → G)**, each writing intermediate artifacts and summary JSON (row counts, null rates, sanity checks) for auditability. Full column-by-column definitions, ICD/keyword rules, and censor logic live in **[`build_cohort/README.md`](build_cohort/README.md)**.

### Key definitions (see config for exact rules)
- **Index event:** first encounter with a *primary* `R07` chest-pain diagnosis, after a left-censor window and before a right-censor that guarantees 90 days of follow-up.
- **Rural proxy:** Kansas patients are `rural = FALSE` only in six dense urban-core counties (Johnson, Wyandotte, Sedgwick, Shawnee, Douglas, Riley); otherwise `TRUE`. Non-Kansas patients use a block-group population threshold.
- **Geography:** block-group GEOIDs normalized to 12 digits; home ZCTA derived via a spatial join of Tiger centroids to 2020 ZCTA boundaries.

## Modeling

Scripts in `k-means/` load `data/cohort_with_county_context.csv` and study the follow-up gap:

- **Target:** whether a patient had any 90-day follow-up (`had_any_followup_event` / `n_followup_encounters_90d > 0`).
- **Approaches:** K-Means and Gaussian Mixture clustering (with PCA/LDA projections), SVM classification, and a **leakage-controlled Random Forest** that explicitly excludes post-index outcome columns from the feature set.
- **Quadrant analysis** (`quadrant.py`) scores each patient on *clinical need* (pre-index severity indicators) versus *care received*, surfacing the high-need / low-follow-up group.

Top random-forest features (`feature_importances.csv`) include prior 180-day encounter count, census block population, index month, index length of stay, and patient age — i.e. a mix of prior utilization, geography, and demographics.

## Getting started

Requirements: Python 3.13, with `polars`, `duckdb`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `statsmodels`, and (for geography regeneration) `geopandas` + `pygris`.

```bash
# 1. Build the geography lookup (first run only)
python -m build_cohort.gen_ks_bg_zcta

# 2. Build the cohort dataset end-to-end
python -m build_cohort.build_cohort_dataset --phase all
#    (or run phases individually: --phase A, B, C, E, F, G)

# 3. Reproduce the modeling / figures
python k-means/randomforest.py
python k-means/finalclustering.py
python graphs/SLR.py
```

> **Note on paths & data:** the cohort builder expects the raw `2026-ASA-DataFest-Data-Files/` extract (encounters, patients, diagnosis, departments, providers, tigercensuscodes, social_determinants) at the location set in `build_cohort/cohort_config.py`. The modeling scripts read from `data/` and use Windows-style paths (`data\\...`); adjust for your OS if needed. The pre-built `data/cohort_analysis_dataset.csv` lets you skip straight to modeling.

## Data & ethics

This analysis uses de-identified EHR data provided for the ASA DataFest competition. Ages are binned, geography is aggregated to census units, and SDOH "positive" flags are heuristic screening signals — **not** clinical adjudication. The mortality outcome is a vital-status flag, not a literal death-within-365-days check. Results are exploratory and intended for the competition, not for clinical or policy decisions.

## Acknowledgments

Built for the **2026 American Statistical Association DataFest**.
