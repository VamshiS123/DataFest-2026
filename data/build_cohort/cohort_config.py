"""
Constants for the chest-pain cohort analysis dataset (audit-friendly).

Date logic matches prior scripts in chest_pain_analysis/02_build_cohort.py with an
added right-censor on the index date for 90-day follow-up.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

# Paths
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]  # datafest/
DATA_DIR = PROJECT_ROOT / "2026-ASA-DataFest-Data-Files"
# Built by `python -m build_cohort.gen_ks_bg_zcta` (Tiger BG centroids ∩ 2020 ZCTA cb)
KS_GEOID12_ZCTA_PARQUET = PACKAGE_DIR / "resources" / "ks_geoid12_zcta20.parquet"
CACHE_DIR = PACKAGE_DIR.parent / "cache"
INTERMEDIATE_DIR = CACHE_DIR / "intermediate"

# Intermediate artifacts
R07_KEYS_PARQUET = INTERMEDIATE_DIR / "r07_diagnosis_keys.parquet"
PHASE_B_INDEX_PARQUET = INTERMEDIATE_DIR / "phase_b_index_encounters.parquet"
PHASE_B_SUMMARY_JSON = INTERMEDIATE_DIR / "phase_b_summary.json"
PHASE_C_GROUPS_ABCD_PARQUET = INTERMEDIATE_DIR / "phase_c_groups_abcd.parquet"
PHASE_C_SUMMARY_JSON = INTERMEDIATE_DIR / "phase_c_summary.json"
PHASE_E_PRIOR_180D_PARQUET = INTERMEDIATE_DIR / "phase_e_prior_180d.parquet"
PHASE_E_SUMMARY_JSON = INTERMEDIATE_DIR / "phase_e_summary.json"
PHASE_F_FOLLOW_WINDOW_PARQUET = INTERMEDIATE_DIR / "phase_f_follow_window.parquet"
PHASE_F_90D_PARQUET = INTERMEDIATE_DIR / "phase_f_groups_f.parquet"
PHASE_F_SUMMARY_JSON = INTERMEDIATE_DIR / "phase_f_summary.json"
PHASE_G_SUMMARY_JSON = INTERMEDIATE_DIR / "phase_g_summary.json"

PRE_INDEX_LOOKBACK_DAYS = 180
POST_INDEX_FOLLOW_DAYS = 90

# DuckDB / Polars: encounters CSV row alias must be `e` for this expression.
DUCK_ENCOUNTER_DATE_SQL = """
COALESCE(
  CASE
    WHEN NULLIF(TRIM(CAST(e."Date" AS VARCHAR)), '') IS NULL THEN NULL
    WHEN TRIM(CAST(e."Date" AS VARCHAR)) ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}$'
      THEN CAST(strptime(TRIM(CAST(e."Date" AS VARCHAR)), '%Y-%m-%d') AS DATE)
    WHEN TRIM(CAST(e."Date" AS VARCHAR)) ~ '^[0-9]{1,2}/[0-9]{1,2}/[0-9]{2,4}$'
      THEN CAST(strptime(TRIM(CAST(e."Date" AS VARCHAR)), '%m/%d/%y') AS DATE)
    ELSE NULL
  END,
  make_date(
    TRY_CAST(NULLIF(TRIM(CAST(e."AdmitYear" AS VARCHAR)), '') AS INTEGER),
    TRY_CAST(NULLIF(TRIM(CAST(e."AdmitMonth" AS VARCHAR)), '') AS INTEGER),
    TRY_CAST(NULLIF(TRIM(CAST(e."AdmitDay" AS VARCHAR)), '') AS INTEGER)
  )
)
"""

CSV_ENCOUNTER = DATA_DIR / "encounters.csv"
CSV_PATIENT = DATA_DIR / "patients.csv"
CSV_DIAGNOSIS = DATA_DIR / "diagnosis.csv"
CSV_DEPARTMENT = DATA_DIR / "departments.csv"
CSV_PROVIDER = DATA_DIR / "providers.csv"
CSV_TIGER = DATA_DIR / "tigercensuscodes.csv"
CSV_SDOH = DATA_DIR / "social_determinants.csv"

OUTPUT_COHORT_CSV = CACHE_DIR / "cohort_analysis_dataset.csv"
OUTPUT_COHORT_PARQUET = CACHE_DIR / "cohort_analysis_dataset.parquet"

# Cohort windows
LEFT_CENSOR_START = date(2022, 1, 1)
LEFT_CENSOR_END = date(2022, 3, 31)  # inclusive: first 90 calendar days of 2022
RIGHT_CENSOR_INDEX_LAST = date(2025, 10, 2)  # exclude index strictly after this date
FOLLOWUP_END_ANCHOR = date(2025, 12, 31)  # for days_to_right_censor / lite flag

# ICD-10 prefixes / ranges (string prefix checks; document in README)
CARDIAC_ISCHEMIC_PREFIXES = tuple(f"I{i}" for i in range(20, 26))  # I20–I25
HF_PREFIXES = ("I50",)
AF_PREFIXES = ("I48",)

# Pre-index / outcome cardiac primary dx (I20–I25)
OUTCOME_ISCHEMIC_PREFIXES = CARDIAC_ISCHEMIC_PREFIXES
MI_PREFIXES = ("I21",)

HTN_PREFIXES = ("I10",)
DM_PREFIXES = ("E11",)
COPD_PREFIXES = ("J44",)
ANXIETY_PREFIXES = ("F41",)

# R07 subcategory rules (DiagnosisValue normalized to upper for matching)
R07_PLEURITIC = ("R07.1", "R07.10", "R07.11", "R07.12", "R07.13", "R07.14", "R07.19")
R07_PRECORDIAL = ("R07.2",)
R07_OTHER_CHEST = ("R07.3", "R07.30", "R07.31", "R07.38", "R07.39")
R07_UNSPECIFIED_PAIN = ("R07.4", "R07.40", "R07.41", "R07.42", "R07.49")
R07_OTHER = ("R07.8", "R07.81", "R07.82", "R07.83", "R07.84", "R07.89")
R07_UNSPECIFIED = ("R07.9",)

# Boolean: cardiac candidate at index (TRUE for R07.9, R07.89, R07.2, R07.4 family codes)
CARDIAC_CANDIDATE_EXACT = frozenset(
    [
        "R07.9",
        "R07.89",
        "R07.2",
        "R07.4",
        "R07.40",
        "R07.41",
        "R07.42",
        "R07.49",
    ]
)
CLEARLY_NON_CARDIAC_SUBCAT = frozenset(
    [
        "R07.1_pleuritic",
    ]
)

# Specialty / visit keyword maps (lower-cased at match time)
KEYWORD_ED_TYPE = ("emergency", "e.d", "ed ")
KEYWORD_URGENT_CARE = ("urgent care", "urgentcare")
KEYWORD_PRIMARY_CARE_SPECIALTY = (
    "family medicine",
    "internal medicine",
    "primary care",
    "general practice",
    "pediatric",
    "pediatrics",
    "geriatric",
    "hospitalist",
)
KEYWORD_CARDIOLOGY = ("cardio", "heart failure", "electrophysiology")
KEYWORD_IMAGING_VISIT = (
    "radiology",
    "mri",
    "ct ",
    "ultrasound",
    "echo",
    "nuclear",
    "imaging",
    "x-ray",
    "xray",
)

# 90d pathway detectors (lower-cased)
STRESS_TEST_KEYWORDS = (
    "stress",
    "echo",
    "nuclear",
    "cardiac ct",
    "cardiac mri",
    "cardiopulmonary",
)
CATH_KEYWORDS = ("cath", "angiogram", "pci", "interventional")

# Non-KS rural-like heuristic when only block-group population is known (optional tier)
RURAL_SMALL_BLOCKGROUP_POP_MAX = 2500

# Kansas counties treated as **dense urban cores** only (5-digit state+county FIPS).
# Other KS counties with a known county FIPS are `is_rural_proxy` = TRUE (nonmetro / rural
# and suburban fringe for this analysis). This is intentionally tighter than full OMB CBSA
# county lists so the flag matches a predominantly-rural referral pattern.
KS_URBAN_METRO_COUNTY_FIPS5: frozenset[str] = frozenset(
    {
        "20091",  # Johnson — Kansas City core
        "20209",  # Wyandotte — Kansas City core
        "20173",  # Sedgwick — Wichita core
        "20177",  # Shawnee — Topeka core
        "20045",  # Douglas — Lawrence
        "20161",  # Riley — Manhattan
    }
)

# SDOH domain slugs (column prefixes sdoh_<domain>_asked / _positive)
SDOH_DOMAINS = (
    "alcohol_use",
    "depression",
    "financial_strain",
    "food_insecurity",
    "housing_stability",
    "ipv",
    "physical_activity",
    "social_connections",
    "stress",
    "transportation",
    "utilities",
)

# Raw `Domain` values in social_determinants.csv -> slug (case-insensitive keys)
SDOH_DOMAIN_RAW_TO_SLUG: dict[str, str] = {
    "alcohol use": "alcohol_use",
    "depression": "depression",
    "financial resource strain": "financial_strain",
    "food insecurity": "food_insecurity",
    "housing stability": "housing_stability",
    "intimate partner violance": "ipv",
    "intimate partner violence": "ipv",
    "physical activity": "physical_activity",
    "social connections": "social_connections",
    "stress": "stress",
    "transportation needs": "transportation",
    "utilities": "utilities",
}


def sdoh_slug_from_raw(domain_raw: str | None) -> str | None:
    if domain_raw is None:
        return None
    s = str(domain_raw).strip()
    if not s or s.upper() == "NA":
        return None
    return SDOH_DOMAIN_RAW_TO_SLUG.get(s.lower())


def sdoh_answer_positive(slug: str, answer: str | None, display_name: str | None) -> bool:
    """
    Heuristic risk-positive flag from free-text answer + display name.
    Documented in README (Phase G); tuned for screening-style responses, not clinical adjudication.
    """
    a = (answer or "").strip().lower()
    d = (display_name or "").strip().lower()
    blob = f"{a} {d}".strip()
    if not blob:
        return False

    if a in ("no", "n", "none", "0", "not at all", "never true", "never", "no difficulty"):
        if slug != "physical_activity":
            return False

    if any(
        x in a
        for x in (
            "patient unable",
            "patient declined",
            "declined to answer",
            "don't know",
            "dont know",
            "unknown",
            "n/a",
            "not asked",
        )
    ):
        return False

    freq_positive = ("several days", "more than half", "nearly every day", "always", "often true", "sometimes true")
    if any(x in a for x in freq_positive):
        return True
    if a in ("yes", "y", "true", "1"):
        return True

    if slug == "alcohol_use":
        return any(k in blob for k in ("heavy", "daily", "weekly", "binge", "too much", "risk", "6 or more"))
    if slug == "depression":
        return any(k in blob for k in ("depressed", "hopeless", "little interest", "down", "sad"))
    if slug == "financial_strain":
        return any(k in blob for k in ("very hard", "hard", "could not afford", "couldn't afford", "strain"))
    if slug == "food_insecurity":
        return any(k in blob for k in ("food insecurity", "ran out", "hungry", "could not afford food"))
    if slug == "housing_stability":
        return any(k in blob for k in ("homeless", "unstable", "could not pay", "housing instability", "evict"))
    if slug == "ipv":
        return any(k in blob for k in ("hurt", "threat", "scared", "violence", "force", "hit"))
    if slug == "physical_activity":
        return any(
            k in blob
            for k in (
                "sedentary",
                "0 days",
                "almost never",
                "rarely active",
                "less than 10",
                "not at all active",
                "never exercise",
            )
        )
    if slug == "social_connections":
        return any(k in blob for k in ("isolated", "lonely", "lack support", "little emotional", "rarely"))
    if slug == "stress":
        return any(k in blob for k in ("overwhelming", "very high", "severe", "a great deal", "extreme"))
    if slug == "transportation":
        return any(k in blob for k in ("no transport", "lack medical", "unable to get", "could not get"))
    if slug == "utilities":
        return any(k in blob for k in ("shut off", "threaten", "could not pay", "utilities shut"))
    return False


def r07_subcategory(diagnosis_value: str | None) -> str:
    """Map ICD-10 DiagnosisValue (trimmed, case-insensitive R07*) to analysis subcategory."""
    v = (diagnosis_value or "").strip().upper()
    if not v.startswith("R07"):
        return "other_R07"
    if v.startswith("R07.1"):
        return "R07.1_pleuritic"
    if v.startswith("R07.2"):
        return "R07.2_precordial"
    if v.startswith("R07.3"):
        return "R07.3_other_chest"
    if v.startswith("R07.4"):
        return "R07.4_unspecified"
    if v == "R07.89":
        return "R07.8_other"
    if v.startswith("R07.8"):
        return "R07.8_other"
    if v.startswith("R07.9"):
        return "R07.9_unspecified"
    return "other_R07"


def is_index_cardiac_candidate(diagnosis_value: str | None) -> bool:
    """TRUE for R07.9, R07.89, R07.2*, R07.4*; FALSE for clearly non-cardiac (e.g. R07.1*)."""
    v = (diagnosis_value or "").strip().upper()
    if v.startswith("R07.1"):
        return False
    if v.startswith("R07.89"):
        return True
    if v.startswith("R07.9"):
        return True
    if v.startswith("R07.2"):
        return True
    if v.startswith("R07.4"):
        return True
    return False


def smoking_status_clean(status: str | None) -> str:
    s = (status or "").strip().lower()
    if not s or s in ("unknown", "unk", "na", "n/a", "not asked", "not documented"):
        return "unknown"
    if "never" in s or "non-smok" in s or "non smok" in s:
        return "never"
    if "former" in s or "quit" in s or "ex-smok" in s or "ex smok" in s or "past" in s:
        return "former"
    if "current" in s or "every day" in s or "daily" in s or "smokes" in s or "smoker" in s:
        return "current"
    return "unknown"


def patient_age_group_from_age(age: int | float | None) -> str:
    if age is None:
        return "unknown"
    try:
        age = int(age)
    except (TypeError, ValueError):
        return "unknown"
    if age < 0:
        return "unknown"
    if age < 30:
        return "<30"
    if age < 45:
        return "30-44"
    if age < 55:
        return "45-54"
    if age < 65:
        return "55-64"
    if age < 75:
        return "65-74"
    return "75+"


def patient_age_bin_five_year(age: int | float | None) -> str:
    """Five-year band label from approximate integer age; 'unknown' if missing."""
    if age is None:
        return "unknown"
    try:
        age = int(age)
    except (TypeError, ValueError):
        return "unknown"
    if age < 0:
        return "unknown"
    lo = (age // 5) * 5
    return f"{lo}-{lo + 4}"
