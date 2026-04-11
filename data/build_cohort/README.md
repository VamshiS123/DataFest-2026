# Chest pain cohort dataset builder

Scripts in this folder produce `cache/cohort_analysis_dataset.csv` and `.parquet` as the single analysis table.

## Running

From `chest_pain_analysis/` (activate the project venv if you use one):

Before the first Phase C run (or after updating `tigercensuscodes.csv`), build the Kansas BG→ZCTA lookup used for `patient_home_zcta5`:

```bash
python -m build_cohort.gen_ks_bg_zcta
```

Then run phases:

```bash
python -m build_cohort.build_cohort_dataset --phase A
python -m build_cohort.build_cohort_dataset --phase B
python -m build_cohort.build_cohort_dataset --phase C
python -m build_cohort.build_cohort_dataset --phase E
python -m build_cohort.build_cohort_dataset --phase F
python -m build_cohort.build_cohort_dataset --phase G
python -m build_cohort.build_cohort_dataset --phase all   # A → B → C → E → F → G
```

Phase A writes `cache/intermediate/phase_a_summary.json` (row counts, join-key checks, column dtypes). Subsequent phases will append intermediate artifacts and finalize column documentation here.

## Phase B (completed)

Index definition: first encounter (by `index_date`, then `EncounterKey`) with **primary** diagnosis whose `DiagnosisKey` appears in `diagnosis.csv` under the same R07 filter as `01_load_and_inspect.py` (`DiagnosisValue` prefix `R07`, or `GroupCode` in `{R07, ICD-10-CM: R07}`). `index_date` prefers `Date` (ISO `YYYY-MM-DD` or `M/D/YY` slash) and falls back to `make_date(AdmitYear, AdmitMonth, AdmitDay)`.

| Step | Count |
| --- | ---: |
| Distinct R07 `DiagnosisKey` values | 231 |
| Encounters with primary R07 | 45,264 |
| Distinct patients with any primary R07 | 24,596 |
| Rows dropped (missing date or patient) | 0 |
| Patients after first-R07-per-patient | 24,596 |
| Excluded: index in left-censor window (2022-01-01 — 2022-03-31 inclusive) | 1,699 |
| After left censor | 22,897 |
| Excluded: index after right-censor last day (2025-10-02) | 1,415 |
| **Final cohort patients** | **21,482** |

Sanity: `sanity_encounters_prior_r07_strictly_before_index` = 0 (no other primary-R07 encounter strictly before the index row for the same patient).

Artifacts: `cache/intermediate/r07_diagnosis_keys.parquet`, `cache/intermediate/phase_b_index_encounters.parquet`, `cache/intermediate/phase_b_summary.json`.

## Phase C (completed)

Joins Phase B index rows to deduplicated `diagnosis` (one row per `DiagnosisKey`), `departments`, `providers`, `patients`, and `tigercensuscodes` (block-group GEOID normalized to 12 digits, matching the approach in `02_build_cohort.py`).

- **Output:** `cache/intermediate/phase_c_groups_abcd.parquet` (21,482 rows, 51 columns: Groups A–D).
- **Null rates:** `cache/intermediate/phase_c_summary.json` (`null_rates` per column).
- **`index_dow`:** Monday = 0 through Sunday = 6 (`index_date.dt.weekday() - 1` in Polars).
- **`patient_age_*`:** Approximate age = `index_year - PatientBirthYearBin` when the bin is in `[1900, index_year]`; otherwise age bins are `"unknown"`.
- **Geography / GEOID:** `CensusBlockGroupFipsCode` is forced to `Utf8` in the patient read; block-group GEOID for joins uses `geo_normalize.normalize_block_group_geoid12` (12 digits; 15-digit block codes use the block-group prefix).
- **`patient_same_county_as_index_department`:** `TRUE` when the patient’s home block-group **county** (first five digits of the 12-digit GEOID) equals the index department’s **county** derived from `departments.CensusTract` (11-digit tract GEOID, zero-padded). Null if either side is missing.
- **`patient_census_county_fips_5` / `index_department_census_county_fips_5`:** Five-digit state+county FIPS. **`patient_census_tract_geoid_11`:** tract GEOID from the patient’s block group (first 11 digits).
- **`patient_home_zcta5`:** 2020 ZCTA (ZIP Code Tabulation Area) from a **spatial join** of Tiger `CENTLAT`/`CENTLON` to national 2020 ZCTA cartographic boundaries (`pygris`). Mapping file: `build_cohort/resources/ks_geoid12_zcta20.parquet` — regenerate with `python -m build_cohort.gen_ks_bg_zcta` (requires `geopandas`, `pygris`). If the file is absent, this column is null.
- **`is_rural_proxy`:** **Kansas** patients with a valid county FIPS: `FALSE` only in **six dense urban-core counties** (`KS_URBAN_METRO_COUNTY_FIPS5`: Johnson, Wyandotte, Sedgwick, Shawnee, Douglas, Riley); `TRUE` everywhere else in Kansas (including many OMB “metro” fringe counties). **Non-Kansas** patients: `TRUE` when `census_block_population <= cohort_config.RURAL_SMALL_BLOCKGROUP_POP_MAX` (default 2500); otherwise null if population is unknown. (The old “≤500 people per block group” rule almost never fired for typical block groups.)

## Phase E (completed)

**Group E** — for each cohort patient, all **other** encounters (same `PatientDurableKey`) with encounter date in `[index_date - 180 days, index_date)` (index calendar day excluded). Joins `departments` for specialty text and a deduplicated `diagnosis` map for primary ICD strings.

| Output column | Rule (summary) |
| --- | --- |
| `n_encounters_prior_180d` | Distinct `EncounterKey` in window |
| `n_ed_visits_prior_180d` | Encounters where `Type` or `DepartmentSpecialty` matches `KEYWORD_ED_TYPE` (substring, lowercased) |
| `n_cardiology_visits_prior_180d` | `DepartmentSpecialty` matches `KEYWORD_CARDIOLOGY` |
| `had_prior_cardiac_dx` | Primary `DiagnosisValue` starts with **I20–I25**, **I50**, or **I48** |
| `had_prior_chest_pain` | Primary `DiagnosisKey` in R07 key list (same as Phase B); **expect 0** patients with TRUE under first-R07 cohort definition |
| `had_prior_hypertension_dx` / **diabetes** / **copd** / **anxiety** | Primary value starts with **I10** / **E11** / **J44** / **F41** |

Artifacts: `cache/intermediate/phase_e_prior_180d.parquet` (one row per `patient_key`, 10 columns), `cache/intermediate/phase_e_summary.json` (null rates, sanity count, `n_encounters_prior_180d` p50/p90/max). Example distribution on last run: p50 = 3, p90 = 17, max = 168 encounters in the 180-day pre-index window.

## Phase F (completed)

**Group F** — post-index window: **`enc_date > index_date` and `enc_date <= index_date + 90 days`**, excluding the index encounter. (This is stricter than `03_pathway_mapping.py`, which used `enc_date >= index_date`; the +1-day start matches the cohort build spec.)

- **Staging:** `cache/intermediate/phase_f_follow_window.parquet` (all cohort follow-up encounter rows in the window, with department text).
- **Output:** `cache/intermediate/phase_f_groups_f.parquet` (one row per `patient_key`, 18 columns).
- **Pathway labels:** `pathway_90d.py` mirrors `03_pathway_mapping.py` precedence (cath → inpatient cardiac → stress/imaging → cardiology clinic → ED R07 revisit → primary care → other).
- **`terminal_state`:** Highest-priority meaningful event (same tie-break as Phase 3: priority desc, then earliest `enc_date`). `ed_revisit_chest_pain` is reported as **`ed_revisit_only`**. Patients with no meaningful pathway rows get **`no_follow_up_events`**.
- **`pathway_sequence`:** Chronological meaningful events, slug-mapped (`primary_care`, `stress_test`, `cardiology`, `cath`, `hospital_cardiac`, `ed_chest_pain`), consecutive duplicates collapsed, **max 10**, **`|`-delimited**.
- **User-facing flags:** `had_stress_test_90d` / `had_cath_90d` use `VisitType` + `DepartmentName` + `STRESS_TEST_KEYWORDS` / `CATH_KEYWORDS`. `had_cardiology_visit_90d` uses `KEYWORD_CARDIOLOGY` on `DepartmentSpecialty`. `had_ed_revisit_chest_pain_90d` uses ED-like visit (`IsEdVisit` or emergency keywords on type/specialty) and primary diagnosis in the R07 key list. `had_hospital_admission_90d` if `AdmissionInstant` is non-empty. `had_cardiac_admission_90d` if inpatient-like **and** primary cardiac (I20–I25, I50) **and** admitted.

**Summary:** `cache/intermediate/phase_f_summary.json` (`terminal_state_counts`, null rates). On the last run, `no_follow_up_events` ≈ 9.8k (~45%); distribution is in the same ballpark as prior Phase 3 (~41%) with the stricter start date.

## Phase G (completed)

**Final outputs:** `cache/cohort_analysis_dataset.parquet` and `cache/cohort_analysis_dataset.csv` (**21,482 rows × 110 columns** after the Phase C geography update). Machine-readable **per-column `dtype` and `null_rate`** are in `cache/intermediate/phase_g_summary.json`. Exact column order is defined in `build_cohort/column_order.py` (`COHORT_DATASET_COLUMN_ORDER`).

### Group G — 90-day outcomes

| Column | Rule |
| --- | --- |
| `outcome_received_cardiac_workup` | `had_stress_test_90d` OR `had_cath_90d` OR `had_cardiology_visit_90d` (from Phase F) |
| `outcome_primary_cardiac_dx_90d` | Any follow-up encounter (same window as Phase F) with primary ICD **I20–I25** on joined `diagnosis` text |
| `outcome_mi_90d` | Any primary ICD starting **I21** in that window |
| `outcome_any_cardiac_dx_90d` | Primary **I20–I25**, **I50**, or **I48** in that window |
| `outcome_death_within_year_of_index` | **`patients.csv` has no year-of-death field**; this column is set equal to **`is_deceased`** (VitalStatus-derived). It is **not** a literal “death within 365 days” check. |

### Group H — SDOH (±90 days of index)

- Join `social_determinants` to `encounters` on `EncounterKey`, keep rows where `abs(enc_date − index_date) ≤ 90` and `PatientDurableKey` is in the cohort.
- Raw `Domain` values are mapped to slugs via `cohort_config.SDOH_DOMAIN_RAW_TO_SLUG` (covers typos such as “intimate partner violance”).
- **`sdoh_<domain>_asked`:** at least one mapped row in that domain in the window.
- **`sdoh_<domain>_positive`:** heuristic from `cohort_config.sdoh_answer_positive(slug, AnswerText, DisplayName)` — combines common affirmative / high-frequency screening answers (e.g. PHQ-style “several days”, “more than half the days”) with slug-specific substrings (documented in code). **Not** clinical adjudication; expect false positives/negatives.
- **`sdoh_any_screened` / `sdoh_any_positive`:** OR across domains.

### Group I — Quality flags

| Column | TRUE when |
| --- | --- |
| `flag_missing_sex` | `sex_assigned_at_birth` empty / “unknown” / “unspecified” (case-insensitive) |
| `flag_missing_census` | `census_block_group_fips` missing/empty **or** `census_block_has_location` is false |
| `flag_missing_department` | `index_department_key` or `index_department_name` missing/blank |
| `flag_right_censored_lite` | `index_date + 90d > 2025-12-31` (expect **FALSE** for all cohort rows given the index right-censor rule; sanity check) |

**Intermediate:** `cache/intermediate/phase_g_outcomes_dx.parquet`, `cache/intermediate/phase_g_sdoh_long.parquet`.

## Phase A (completed)

Aggregates are written to `cache/intermediate/phase_a_summary.json` (includes per-file column names and Polars-inferred dtypes). Summary:

| Source | Rows |
| --- | ---: |
| encounters | 7,675,801 |
| patients | 947,685 |
| diagnosis | 1,531,262 |
| departments | 11,597 |
| providers | 299,075 |
| tigercensuscodes | 2,463 |
| social_determinants | 3,977,901 |

Join checks use `TRY_CAST(... AS BIGINT)` on durable keys and diagnosis keys to match the cast strategy used in earlier analysis scripts. Notable findings for downstream phases:

- **Patients:** `349,440` distinct `PatientDurableKey` values in encounters appear in `patients.csv`; `10,320` distinct keys appear only in encounters (`335,914` encounter rows reference those keys). Cohort logic should inner-join patients or explicitly document exclusions.
- **Diagnosis:** `diagnosis.csv` has `148,707` duplicate rows beyond `COUNT(DISTINCT DiagnosisKey)`; dimension joins should deduplicate on `DiagnosisKey` (e.g. `QUALIFY ROW_NUMBER() ... = 1` or an equivalent).
- **Primary diagnosis:** `1,579,350` encounter rows have a `PrimaryDiagnosisKey` that does not match any row in `diagnosis.csv` after typed join (legacy / retired codes expected; document nulls on ICD fields when building features).
- **Tiger / GEOID:** large encounter-level orphan counts reflect block groups present on the patient row but absent from the small `tigercensuscodes` extract; `flag_missing_census` will capture many of these.
- **SDOH:** `2,693,490` social-determinant rows reference an `EncounterKey` not found in `encounters.csv` (different extract or historical encounters); joins for SDOH should tolerate orphans.

## Column dictionary

- **Order & names:** `build_cohort/column_order.py` → `COHORT_DATASET_COLUMN_ORDER` (110 entries: A–I).
- **Types & null rates:** `cache/intermediate/phase_g_summary.json` → keys `dtypes`, `null_rates`.
- **Semantics by phase:** sections Phase C (A–D), E, F, G above; `cohort_config.py` for censor dates, ICD/keyword lists, rural threshold, and SDOH positive heuristics.

## Configuration

Editable constants live in `cohort_config.py` (paths, censor dates, ICD prefixes, keyword lists, SDOH domain list, `KS_URBAN_METRO_COUNTY_FIPS5`, `RURAL_SMALL_BLOCKGROUP_POP_MAX` for non-KS rural heuristic).
