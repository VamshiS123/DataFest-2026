"""
Build the analysis-ready chest pain cohort dataset (phased pipeline).

Phase A: load paths, row counts, join-key integrity, schemas (no row previews).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

def _duck_instr_lower_or(col_sql: str, needles: tuple[str, ...]) -> str:
    parts = []
    for n in needles:
        safe = str(n).replace("'", "''")
        parts.append(f"instr(lower({col_sql}), '{safe}') > 0")
    return "(" + " OR ".join(parts) + ")"


def _duck_starts_upper_or(col_sql: str, prefixes: tuple[str, ...]) -> str:
    parts = [f"starts_with(upper({col_sql}), '{p.upper()}')" for p in prefixes]
    return "(" + " OR ".join(parts) + ")"


from .cohort_config import (
    AF_PREFIXES,
    ANXIETY_PREFIXES,
    CACHE_DIR,
    COPD_PREFIXES,
    CSV_DEPARTMENT,
    CSV_DIAGNOSIS,
    CSV_ENCOUNTER,
    CSV_PATIENT,
    CSV_PROVIDER,
    CSV_SDOH,
    CSV_TIGER,
    DATA_DIR,
    DUCK_ENCOUNTER_DATE_SQL,
    DM_PREFIXES,
    FOLLOWUP_END_ANCHOR,
    HF_PREFIXES,
    HTN_PREFIXES,
    INTERMEDIATE_DIR,
    OUTPUT_COHORT_CSV,
    OUTPUT_COHORT_PARQUET,
    KEYWORD_CARDIOLOGY,
    KEYWORD_ED_TYPE,
    KEYWORD_IMAGING_VISIT,
    KEYWORD_PRIMARY_CARE_SPECIALTY,
    KEYWORD_URGENT_CARE,
    LEFT_CENSOR_END,
    LEFT_CENSOR_START,
    MI_PREFIXES,
    OUTCOME_ISCHEMIC_PREFIXES,
    PHASE_B_INDEX_PARQUET,
    PHASE_B_SUMMARY_JSON,
    PHASE_C_GROUPS_ABCD_PARQUET,
    PHASE_C_SUMMARY_JSON,
    PHASE_E_PRIOR_180D_PARQUET,
    PHASE_E_SUMMARY_JSON,
    PHASE_F_90D_PARQUET,
    PHASE_F_FOLLOW_WINDOW_PARQUET,
    PHASE_F_SUMMARY_JSON,
    POST_INDEX_FOLLOW_DAYS,
    PRE_INDEX_LOOKBACK_DAYS,
    R07_KEYS_PARQUET,
    KS_GEOID12_ZCTA_PARQUET,
    KS_URBAN_METRO_COUNTY_FIPS5,
    RIGHT_CENSOR_INDEX_LAST,
    RURAL_SMALL_BLOCKGROUP_POP_MAX,
    is_index_cardiac_candidate,
    patient_age_bin_five_year,
    patient_age_group_from_age,
    r07_subcategory,
    smoking_status_clean,
)

from . import phase_g_assemble

from .geo_normalize import normalize_block_group_geoid12, normalize_tract_geoid11

from .pathway_90d import (
    PATHWAY_PRIORITY,
    load_diagnosis_keys_for_prefixes,
    pathway_event_expr,
    pathway_sequence_from_events,
    terminal_display_name,
    user_cardiology_visit_expr,
    user_cath_expr,
    user_ed_like_expr,
    user_primary_care_expr,
    user_stress_test_expr,
)


def _polars_schema(path: Path) -> dict[str, str]:
    sch = pl.scan_csv(path, infer_schema_length=10000).collect_schema()
    return {name: str(dtype) for name, dtype in sch.items()}


def phase_a() -> dict[str, Any]:
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    con.execute(f"PRAGMA threads={max(1, __import__('os').cpu_count() or 4)}")

    files = {
        "encounters": str(CSV_ENCOUNTER),
        "patients": str(CSV_PATIENT),
        "diagnosis": str(CSV_DIAGNOSIS),
        "departments": str(CSV_DEPARTMENT),
        "providers": str(CSV_PROVIDER),
        "tigercensuscodes": str(CSV_TIGER),
        "social_determinants": str(CSV_SDOH),
    }

    row_counts: dict[str, int] = {}
    for label, p in files.items():
        cnt = con.execute(
            f"SELECT COUNT(*) AS n FROM read_csv_auto('{p}', header=true, sample_size=-1)"
        ).fetchone()[0]
        row_counts[label] = int(cnt)

    schemas = {label: _polars_schema(Path(p)) for label, p in files.items()}

    # Join-key checks (orphan / null rates). Typed BIGINT keys match downstream Polars casts.
    join_sql = """
    WITH enc AS (
      SELECT
        TRY_CAST("PatientDurableKey" AS BIGINT) AS pk,
        TRY_CAST("PrimaryDiagnosisKey" AS BIGINT) AS dxk,
        TRY_CAST("DepartmentKey" AS BIGINT) AS depk,
        TRY_CAST("AttendingProviderDurableKey" AS BIGINT) AS attk
      FROM read_csv_auto(?, header=true, sample_size=-1)
    ),
    pat AS (
      SELECT
        TRY_CAST("DurableKey" AS BIGINT) AS dk,
        "CensusBlockGroupFipsCode" AS cbg
      FROM read_csv_auto(?, header=true, sample_size=-1)
    ),
    dx AS (SELECT TRY_CAST("DiagnosisKey" AS BIGINT) AS dk FROM read_csv_auto(?, header=true, sample_size=-1)),
    dep AS (SELECT TRY_CAST("DepartmentKey" AS BIGINT) AS dk FROM read_csv_auto(?, header=true, sample_size=-1)),
    prov AS (SELECT TRY_CAST("DurableKey" AS BIGINT) AS dk FROM read_csv_auto(?, header=true, sample_size=-1)),
    tiger AS (SELECT CAST("GEOID" AS VARCHAR) AS geoid FROM read_csv_auto(?, header=true, sample_size=-1))
    SELECT
      SUM(CASE WHEN e.pk IS NULL THEN 1 ELSE 0 END) AS enc_patient_null,
      SUM(CASE WHEN e.pk IS NOT NULL AND p.dk IS NULL THEN 1 ELSE 0 END) AS enc_patient_orphan,
      SUM(CASE WHEN e.dxk IS NULL THEN 1 ELSE 0 END) AS enc_primary_dx_null,
      SUM(CASE WHEN e.dxk IS NOT NULL AND dx.dk IS NULL THEN 1 ELSE 0 END) AS enc_primary_dx_orphan,
      SUM(CASE WHEN e.depk IS NULL THEN 1 ELSE 0 END) AS enc_dept_null,
      SUM(CASE WHEN e.depk IS NOT NULL AND dep.dk IS NULL THEN 1 ELSE 0 END) AS enc_dept_orphan,
      SUM(CASE WHEN e.attk IS NULL THEN 1 ELSE 0 END) AS enc_attend_null,
      SUM(CASE WHEN e.attk IS NOT NULL AND prov.dk IS NULL THEN 1 ELSE 0 END) AS enc_attend_orphan,
      SUM(CASE WHEN p.dk IS NOT NULL AND p.cbg IS NULL THEN 1 ELSE 0 END) AS pat_census_null,
      SUM(CASE WHEN p.dk IS NOT NULL AND p.cbg IS NOT NULL AND tg.geoid IS NULL THEN 1 ELSE 0 END) AS pat_census_orphan
    FROM enc e
    LEFT JOIN pat p ON e.pk = p.dk
    LEFT JOIN dx ON e.dxk = dx.dk
    LEFT JOIN dep ON e.depk = dep.dk
    LEFT JOIN prov ON e.attk = prov.dk
    LEFT JOIN tiger tg ON CAST(p.cbg AS VARCHAR) = tg.geoid
    """

    keys = con.execute(
        join_sql,
        [
            str(CSV_ENCOUNTER),
            str(CSV_PATIENT),
            str(CSV_DIAGNOSIS),
            str(CSV_DEPARTMENT),
            str(CSV_PROVIDER),
            str(CSV_TIGER),
        ],
    ).fetchone()
    key_names = [
        "enc_patient_null",
        "enc_patient_orphan",
        "enc_primary_dx_null",
        "enc_primary_dx_orphan",
        "enc_dept_null",
        "enc_dept_orphan",
        "enc_attend_null",
        "enc_attend_orphan",
        "pat_census_null",
        "pat_census_orphan",
    ]
    join_integrity = dict(zip(key_names, (int(x or 0) for x in keys)))

    # Dimension uniqueness (should be 1 row per key)
    dim_checks = {}
    for label, sql in [
        ("patients_durablekey_dupes", 'SELECT COUNT(*) - COUNT(DISTINCT "DurableKey") FROM read_csv_auto(?, header=true, sample_size=-1)'),
        ("diagnosis_key_dupes", 'SELECT COUNT(*) - COUNT(DISTINCT "DiagnosisKey") FROM read_csv_auto(?, header=true, sample_size=-1)'),
        ("departments_key_dupes", 'SELECT COUNT(*) - COUNT(DISTINCT "DepartmentKey") FROM read_csv_auto(?, header=true, sample_size=-1)'),
        ("providers_durablekey_dupes", 'SELECT COUNT(*) - COUNT(DISTINCT "DurableKey") FROM read_csv_auto(?, header=true, sample_size=-1)'),
        ("tiger_geoid_dupes", 'SELECT COUNT(*) - COUNT(DISTINCT "GEOID") FROM read_csv_auto(?, header=true, sample_size=-1)'),
    ]:
        path = {
            "patients_durablekey_dupes": CSV_PATIENT,
            "diagnosis_key_dupes": CSV_DIAGNOSIS,
            "departments_key_dupes": CSV_DEPARTMENT,
            "providers_durablekey_dupes": CSV_PROVIDER,
            "tiger_geoid_dupes": CSV_TIGER,
        }[label]
        dupes = int(con.execute(sql, [str(path)]).fetchone()[0] or 0)
        dim_checks[label] = dupes

    # SDOH: encounter keys present in encounters (spot full join later)
    sdoh_enc = con.execute(
        """
        WITH s AS (
          SELECT TRY_CAST("EncounterKey" AS BIGINT) AS ek
          FROM read_csv_auto(?, header=true, sample_size=-1)
        ),
        e AS (
          SELECT TRY_CAST("EncounterKey" AS BIGINT) AS ek
          FROM read_csv_auto(?, header=true, sample_size=-1)
        )
        SELECT
          SUM(CASE WHEN s.ek IS NULL THEN 1 ELSE 0 END) AS sdoh_encounter_null,
          SUM(CASE WHEN s.ek IS NOT NULL AND e2.ek IS NULL THEN 1 ELSE 0 END) AS sdoh_encounter_orphan
        FROM s
        LEFT JOIN e e2 ON s.ek = e2.ek
        """,
        [str(CSV_SDOH), str(CSV_ENCOUNTER)],
    ).fetchone()
    join_integrity["sdoh_encounter_null"] = int(sdoh_enc[0] or 0)
    join_integrity["sdoh_encounter_orphan"] = int(sdoh_enc[1] or 0)

    patient_overlap = con.execute(
        """
        WITH enc AS (
          SELECT DISTINCT TRY_CAST("PatientDurableKey" AS BIGINT) AS pk
          FROM read_csv_auto(?, header=true, sample_size=-1)
          WHERE TRY_CAST("PatientDurableKey" AS BIGINT) IS NOT NULL
        ),
        pat AS (
          SELECT TRY_CAST("DurableKey" AS BIGINT) AS dk
          FROM read_csv_auto(?, header=true, sample_size=-1)
        )
        SELECT
          (SELECT COUNT(*) FROM enc) AS distinct_encounter_patient_keys,
          (SELECT COUNT(*) FROM pat) AS patient_table_rows,
          (SELECT COUNT(*) FROM enc e INNER JOIN pat p ON e.pk = p.dk) AS encounter_patients_in_patient_dim,
          (SELECT COUNT(*) FROM enc e LEFT JOIN pat p ON e.pk = p.dk WHERE p.dk IS NULL) AS distinct_patient_keys_missing_from_patients
        """,
        [str(CSV_ENCOUNTER), str(CSV_PATIENT)],
    ).fetchone()
    patient_key_summary = {
        "distinct_encounter_patient_keys": int(patient_overlap[0] or 0),
        "patient_table_rows": int(patient_overlap[1] or 0),
        "encounter_patients_in_patient_dim": int(patient_overlap[2] or 0),
        "distinct_patient_keys_missing_from_patients": int(patient_overlap[3] or 0),
    }

    dx_card = con.execute(
        """
        SELECT
          COUNT(*) AS diagnosis_rows,
          COUNT(DISTINCT TRY_CAST("DiagnosisKey" AS BIGINT)) AS distinct_diagnosis_keys
        FROM read_csv_auto(?, header=true, sample_size=-1)
        """,
        [str(CSV_DIAGNOSIS)],
    ).fetchone()
    diagnosis_cardinality = {
        "diagnosis_rows": int(dx_card[0] or 0),
        "distinct_diagnosis_keys": int(dx_card[1] or 0),
        "duplicate_diagnosis_rows": int((dx_card[0] or 0) - (dx_card[1] or 0)),
    }

    summary: dict[str, Any] = {
        "data_dir": str(DATA_DIR),
        "row_counts": row_counts,
        "join_integrity_encounter_grain": join_integrity,
        "patient_key_overlap": patient_key_summary,
        "diagnosis_cardinality": diagnosis_cardinality,
        "dimension_duplicate_rows": dim_checks,
        "schemas": schemas,
    }

    out_path = INTERMEDIATE_DIR / "phase_a_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    con.close()
    return summary


def phase_b() -> dict[str, Any]:
    """
    R07 diagnosis keys, first primary-R07 encounter per patient, left/right censor.
    Writes r07_diagnosis_keys.parquet, phase_b_index_encounters.parquet, phase_b_summary.json.
    """
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    ncpu = max(1, __import__("os").cpu_count() or 4)
    con = duckdb.connect(database=":memory:")
    con.execute(f"PRAGMA threads={ncpu}")

    dx_path = str(CSV_DIAGNOSIS).replace("'", "''")
    enc_path = str(CSV_ENCOUNTER).replace("'", "''")
    lc0 = LEFT_CENSOR_START.isoformat()
    lc1 = LEFT_CENSOR_END.isoformat()
    rc = RIGHT_CENSOR_INDEX_LAST.isoformat()
    out_idx = str(PHASE_B_INDEX_PARQUET).replace("'", "''")
    out_keys = str(R07_KEYS_PARQUET).replace("'", "''")

    # R07 keys (matches 01_load_and_inspect.py: DiagnosisValue starts with R07, GroupCode variants)
    con.execute(
        f"""
        CREATE OR REPLACE VIEW v_dx_r07 AS
        SELECT DISTINCT TRY_CAST("DiagnosisKey" AS BIGINT) AS diagnosis_key
        FROM read_csv_auto('{dx_path}', header=true, sample_size=-1)
        WHERE TRY_CAST("DiagnosisKey" AS BIGINT) IS NOT NULL
          AND (
            starts_with(COALESCE("DiagnosisValue", ''), 'R07')
            OR "GroupCode" = 'R07'
            OR "GroupCode" = 'ICD-10-CM: R07'
          )
        """
    )

    con.execute(
        f"""
        COPY (SELECT * FROM v_dx_r07 ORDER BY diagnosis_key) TO '{out_keys}' (FORMAT PARQUET)
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE VIEW v_enc_r07 AS
        SELECT
          TRY_CAST(e."PatientDurableKey" AS BIGINT) AS patient_key,
          TRY_CAST(e."EncounterKey" AS BIGINT) AS index_encounter_key,
          TRY_CAST(e."PrimaryDiagnosisKey" AS BIGINT) AS index_diagnosis_key,
          ({DUCK_ENCOUNTER_DATE_SQL.strip()}) AS index_date,
          e."Type" AS index_encounter_type,
          e."VisitType" AS index_visit_type,
          TRY_CAST(e."DepartmentKey" AS BIGINT) AS index_department_key,
          e."AdmissionInstant" AS index_admission_instant,
          e."DischargeInstant" AS index_discharge_instant,
          e."AdmissionSource" AS index_admission_source,
          TRY_CAST(e."AttendingProviderDurableKey" AS BIGINT) AS index_attending_provider_key
        FROM read_csv_auto('{enc_path}', header=true, sample_size=-1) e
        INNER JOIN v_dx_r07 r ON TRY_CAST(e."PrimaryDiagnosisKey" AS BIGINT) = r.diagnosis_key
        """
    )

    counts_sql = f"""
    WITH
    enc_r07 AS (SELECT * FROM v_enc_r07),
    enc_dated AS (SELECT * FROM enc_r07 WHERE index_date IS NOT NULL AND patient_key IS NOT NULL),
    first_r07 AS (
      SELECT * FROM enc_dated
      QUALIFY ROW_NUMBER() OVER (PARTITION BY patient_key ORDER BY index_date, index_encounter_key) = 1
    ),
    after_left AS (
      SELECT * FROM first_r07
      WHERE NOT (index_date >= DATE '{lc0}' AND index_date <= DATE '{lc1}')
    ),
    cohort AS (
      SELECT * FROM after_left
      WHERE index_date <= DATE '{rc}'
    )
    SELECT
      (SELECT COUNT(*) FROM v_dx_r07) AS n_r07_diagnosis_keys,
      (SELECT COUNT(*) FROM enc_r07) AS n_encounters_primary_r07,
      (SELECT COUNT(DISTINCT patient_key) FROM enc_r07) AS n_distinct_patients_any_r07_primary,
      (SELECT COUNT(*) FROM enc_r07 WHERE index_date IS NULL OR patient_key IS NULL) AS n_encounters_dropped_missing_date_or_patient,
      (SELECT COUNT(*) FROM enc_dated) AS n_encounters_r07_with_valid_date,
      (SELECT COUNT(DISTINCT patient_key) FROM enc_dated) AS n_patients_first_r07_candidate,
      (SELECT COUNT(*) FROM first_r07) AS n_patients_after_first_r07_per_patient,
      (SELECT COUNT(*) FROM first_r07) - (SELECT COUNT(*) FROM after_left) AS n_patients_excluded_left_censor,
      (SELECT COUNT(*) FROM after_left) AS n_patients_after_left_censor,
      (SELECT COUNT(*) FROM after_left) - (SELECT COUNT(*) FROM cohort) AS n_patients_excluded_right_censor,
      (SELECT COUNT(*) FROM cohort) AS n_patients_final_cohort
    """
    count_row = con.execute(counts_sql).fetchone()
    count_labels = [
        "n_r07_diagnosis_keys",
        "n_encounters_primary_r07",
        "n_distinct_patients_any_r07_primary",
        "n_encounters_dropped_missing_date_or_patient",
        "n_encounters_r07_with_valid_date",
        "n_patients_first_r07_candidate",
        "n_patients_after_first_r07_per_patient",
        "n_patients_excluded_left_censor",
        "n_patients_after_left_censor",
        "n_patients_excluded_right_censor",
        "n_patients_final_cohort",
    ]
    filter_steps = dict(zip(count_labels, (int(x or 0) for x in count_row)))

    prior_check = con.execute(
        f"""
        WITH enc_dated AS (
          SELECT * FROM v_enc_r07 WHERE index_date IS NOT NULL AND patient_key IS NOT NULL
        ),
        first_r07 AS (
          SELECT * FROM enc_dated
          QUALIFY ROW_NUMBER() OVER (PARTITION BY patient_key ORDER BY index_date, index_encounter_key) = 1
        ),
        after_left AS (
          SELECT * FROM first_r07
          WHERE NOT (index_date >= DATE '{lc0}' AND index_date <= DATE '{lc1}')
        ),
        cohort AS (
          SELECT * FROM after_left
          WHERE index_date <= DATE '{rc}'
        )
        SELECT COUNT(*) AS n_prior_r07_rows_strictly_before_index
        FROM cohort c
        JOIN enc_dated e
          ON c.patient_key = e.patient_key
         AND e.index_encounter_key <> c.index_encounter_key
         AND e.index_date < c.index_date
        """
    ).fetchone()[0]
    filter_steps["sanity_encounters_prior_r07_strictly_before_index"] = int(prior_check or 0)

    con.execute(
        f"""
        COPY (
          WITH enc_dated AS (
            SELECT * FROM v_enc_r07 WHERE index_date IS NOT NULL AND patient_key IS NOT NULL
          ),
          first_r07 AS (
            SELECT * FROM enc_dated
            QUALIFY ROW_NUMBER() OVER (PARTITION BY patient_key ORDER BY index_date, index_encounter_key) = 1
          ),
          after_left AS (
            SELECT * FROM first_r07
            WHERE NOT (index_date >= DATE '{lc0}' AND index_date <= DATE '{lc1}')
          ),
          cohort AS (
            SELECT * FROM after_left
            WHERE index_date <= DATE '{rc}'
          )
          SELECT * FROM cohort
        ) TO '{out_idx}' (FORMAT PARQUET)
        """
    )

    n_written = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_idx}')").fetchone()[0]

    summary: dict[str, Any] = {
        "left_censor_inclusive": [lc0, lc1],
        "right_censor_index_last_inclusive": rc,
        "filter_steps": filter_steps,
        "parquet_rows_written": int(n_written or 0),
        "outputs": {
            "r07_diagnosis_keys_parquet": str(R07_KEYS_PARQUET),
            "phase_b_index_encounters_parquet": str(PHASE_B_INDEX_PARQUET),
        },
    }
    PHASE_B_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    con.close()
    return summary


def _expr_contains_any(col: pl.Expr, needles: tuple[str, ...]) -> pl.Expr:
    s = col.fill_null("").str.to_lowercase()
    acc = pl.lit(False)
    for needle in needles:
        acc = acc | s.str.contains(needle, literal=True)
    return acc


def phase_c() -> dict[str, Any]:
    """
    Groups A–D: identifiers, index encounter features, demographics, geography.
    Requires Phase B parquet.
    """
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    if not PHASE_B_INDEX_PARQUET.exists():
        raise FileNotFoundError(f"Missing {PHASE_B_INDEX_PARQUET}; run --phase B first.")

    base = pl.read_parquet(PHASE_B_INDEX_PARQUET)

    dx = (
        pl.read_csv(
            CSV_DIAGNOSIS,
            null_values="NA",
            infer_schema_length=5000,
            schema_overrides={"DiagnosisKey": pl.Float64},
        )
        .with_columns(pl.col("DiagnosisKey").cast(pl.Int64))
        .group_by("DiagnosisKey")
        .agg(
            pl.col("DiagnosisValue").first().alias("index_diagnosis_value"),
            pl.col("DiagnosisName").first().alias("index_diagnosis_name"),
        )
    )

    dept = (
        pl.read_csv(
            CSV_DEPARTMENT,
            null_values="NA",
            infer_schema_length=5000,
            schema_overrides={"DepartmentKey": pl.Float64},
        )
        .with_columns(pl.col("DepartmentKey").cast(pl.Int64))
        .select(
            pl.col("DepartmentKey").alias("index_department_key"),
            pl.col("DepartmentName").alias("index_department_name"),
            pl.col("DepartmentSpecialty").alias("index_department_specialty"),
            pl.col("DepartmentType").alias("index_department_type"),
            pl.col("CensusTract").alias("index_department_census_tract"),
        )
    )

    prov = (
        pl.read_csv(
            CSV_PROVIDER,
            null_values="NA",
            infer_schema_length=5000,
            schema_overrides={"DurableKey": pl.Float64},
        )
        .with_columns(pl.col("DurableKey").cast(pl.Int64))
        .select(
            pl.col("DurableKey").alias("index_attending_provider_key"),
            pl.col("PrimarySpecialty").alias("index_attending_specialty"),
            pl.col("Type").alias("index_attending_type"),
        )
    )

    pat = pl.read_csv(
        CSV_PATIENT,
        null_values="NA",
        infer_schema_length=5000,
        schema_overrides={
            "DurableKey": pl.Float64,
            "PatientBirthYearBin": pl.Float64,
            "CensusBlockGroupFipsCode": pl.Utf8,
        },
    ).with_columns(pl.col("DurableKey").cast(pl.Int64).alias("patient_key"))

    tiger = (
        pl.read_csv(
            CSV_TIGER,
            null_values="NA",
            columns=["GEOID", "PopulationValue"],
            infer_schema_length=5000,
        )
        .with_columns(
            pl.col("GEOID").cast(pl.Utf8).str.replace_all(r"\.0$", "").str.strip_chars().alias("_g_raw"),
        )
        .with_columns(pl.col("_g_raw").str.replace_all(r"[^0-9]", "").alias("_g_digits"))
        .with_columns(
            pl.when(pl.col("_g_digits").str.len_chars() >= 1)
            .then(pl.col("_g_digits").str.zfill(12))
            .otherwise(None)
            .alias("geoid12"),
        )
        .with_columns(
            pl.col("PopulationValue")
            .cast(pl.Utf8, strict=False)
            .str.replace_all(",", "")
            .cast(pl.Float64, strict=False)
            .alias("census_block_population"),
        )
        .group_by("geoid12")
        .agg(pl.col("census_block_population").max())
    )

    df = base.join(dx, left_on="index_diagnosis_key", right_on="DiagnosisKey", how="left")
    df = df.join(dept, on="index_department_key", how="left")
    df = df.join(prov, on="index_attending_provider_key", how="left")
    df = df.join(pat, on="patient_key", how="left")

    df = df.with_columns(
        pl.col("CensusBlockGroupFipsCode")
        .map_elements(lambda x: normalize_block_group_geoid12(x), return_dtype=pl.Utf8)
        .alias("_geoid12_join"),
    )

    df = df.join(tiger, left_on="_geoid12_join", right_on="geoid12", how="left")

    if KS_GEOID12_ZCTA_PARQUET.exists():
        zcta_map = pl.read_parquet(KS_GEOID12_ZCTA_PARQUET)
        df = df.join(zcta_map, left_on="_geoid12_join", right_on="geoid12", how="left")
    else:
        df = df.with_columns(pl.lit(None).cast(pl.Utf8).alias("patient_home_zcta5"))

    _ks_metro = sorted(KS_URBAN_METRO_COUNTY_FIPS5)
    df = df.with_columns(
        pl.col("index_department_census_tract")
        .map_elements(normalize_tract_geoid11, return_dtype=pl.Utf8)
        .alias("_dept_tract11"),
    )
    df = df.with_columns(
        pl.when(pl.col("_geoid12_join").str.len_chars() == 12)
        .then(pl.col("_geoid12_join").str.slice(0, 5))
        .otherwise(None)
        .alias("patient_census_county_fips_5"),
        pl.when(pl.col("_geoid12_join").str.len_chars() == 12)
        .then(pl.col("_geoid12_join").str.slice(0, 11))
        .otherwise(None)
        .alias("patient_census_tract_geoid_11"),
        pl.when(pl.col("_dept_tract11").str.len_chars() == 11)
        .then(pl.col("_dept_tract11").str.slice(0, 5))
        .otherwise(None)
        .alias("index_department_census_county_fips_5"),
    )
    df = df.with_columns(
        pl.when(
            pl.col("patient_census_county_fips_5").is_null()
            | pl.col("index_department_census_county_fips_5").is_null()
        )
        .then(None)
        .otherwise(pl.col("patient_census_county_fips_5") == pl.col("index_department_census_county_fips_5"))
        .alias("patient_same_county_as_index_department"),
    )

    idx_dt = pl.col("index_date").cast(pl.Date)
    anchor = pl.lit(FOLLOWUP_END_ANCHOR).cast(pl.Date)
    admit_dt = pl.col("index_admission_instant").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False)
    disc_dt = pl.col("index_discharge_instant").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False)

    df = df.with_columns(
        pl.col("index_diagnosis_value")
        .map_elements(r07_subcategory, return_dtype=pl.Utf8)
        .alias("index_diagnosis_subcategory"),
        pl.col("index_diagnosis_value")
        .map_elements(lambda x: is_index_cardiac_candidate(x), return_dtype=pl.Boolean)
        .alias("index_is_clearly_cardiac_candidate"),
        idx_dt.dt.year().alias("index_year"),
        idx_dt.dt.month().alias("index_month"),
        (idx_dt.dt.weekday() - pl.lit(1)).alias("index_dow"),
        (anchor - idx_dt).dt.total_days().cast(pl.Int32).alias("days_to_right_censor"),
        admit_dt.is_not_null().alias("index_resulted_in_admission"),
        pl.when(admit_dt.is_not_null() & disc_dt.is_not_null())
        .then((disc_dt - admit_dt).dt.total_seconds() / pl.lit(3600.0))
        .otherwise(None)
        .alias("index_length_of_stay_hours"),
        (
            _expr_contains_any(pl.col("index_encounter_type"), KEYWORD_ED_TYPE)
            | _expr_contains_any(pl.col("index_department_specialty"), ("emergency",))
        ).alias("index_is_ed_visit"),
        (
            _expr_contains_any(pl.col("index_department_specialty"), KEYWORD_URGENT_CARE)
            | _expr_contains_any(pl.col("index_department_name"), KEYWORD_URGENT_CARE)
        ).alias("index_is_urgent_care"),
        _expr_contains_any(pl.col("index_department_specialty"), KEYWORD_PRIMARY_CARE_SPECIALTY).alias(
            "index_is_primary_care"
        ),
        _expr_contains_any(pl.col("index_department_specialty"), KEYWORD_CARDIOLOGY).alias("index_is_cardiology"),
        (
            _expr_contains_any(pl.col("index_visit_type"), KEYWORD_IMAGING_VISIT)
            | _expr_contains_any(pl.col("index_department_name"), KEYWORD_IMAGING_VISIT)
        ).alias("index_is_imaging"),
        pl.col("PatientBirthYearBin")
        .cast(pl.Int64, strict=False)
        .alias("_birth_year_bin_int"),
    )

    iy = pl.col("index_year")
    df = df.with_columns(
        pl.when(
            pl.col("_birth_year_bin_int").is_not_null()
            & (pl.col("_birth_year_bin_int") >= 1900)
            & (pl.col("_birth_year_bin_int") <= iy)
        )
        .then(iy - pl.col("_birth_year_bin_int"))
        .otherwise(None)
        .alias("_approx_age_years"),
    )

    df = df.with_columns(
        pl.col("_approx_age_years")
        .map_elements(patient_age_bin_five_year, return_dtype=pl.Utf8)
        .alias("patient_age_bin_at_index"),
        pl.col("_approx_age_years")
        .map_elements(patient_age_group_from_age, return_dtype=pl.Utf8)
        .alias("patient_age_group"),
        pl.col("SmokingStatus").map_elements(smoking_status_clean, return_dtype=pl.Utf8).alias("smoking_status_clean"),
        pl.col("MyChartStatus")
        .fill_null("")
        .str.to_lowercase()
        .str.contains("activated")
        .alias("mychart_activated"),
        (
            pl.col("VitalStatus")
            .fill_null("")
            .str.to_lowercase()
            .str.contains("deceased")
            | pl.col("VitalStatus").fill_null("").str.to_lowercase().str.contains("expired")
        ).alias("is_deceased"),
        pl.when(
            pl.col("CensusBlockGroupFipsCode")
            .cast(pl.Utf8, strict=False)
            .fill_null("")
            .str.to_uppercase()
            .str.contains("UNSPECIFIED")
        )
        .then(pl.lit(False))
        .when(pl.col("_geoid12_join").is_null())
        .then(pl.lit(False))
        .otherwise(pl.lit(True))
        .alias("census_block_has_location"),
        pl.when(
            pl.col("patient_census_county_fips_5").is_not_null()
            & (pl.col("patient_census_county_fips_5").str.len_chars() == 5)
            & pl.col("patient_census_county_fips_5").str.starts_with("20")
            & pl.col("patient_census_county_fips_5").is_in(_ks_metro)
        )
        .then(pl.lit(False))
        .when(
            pl.col("patient_census_county_fips_5").is_not_null()
            & (pl.col("patient_census_county_fips_5").str.len_chars() == 5)
            & pl.col("patient_census_county_fips_5").str.starts_with("20")
            & (~pl.col("patient_census_county_fips_5").is_in(_ks_metro))
        )
        .then(pl.lit(True))
        .when(pl.col("census_block_population").is_not_null())
        .then(pl.col("census_block_population") <= float(RURAL_SMALL_BLOCKGROUP_POP_MAX))
        .otherwise(None)
        .alias("is_rural_proxy"),
    )

    out = df.select(
        [
            pl.col("patient_key"),
            pl.col("index_encounter_key"),
            pl.col("index_date"),
            pl.col("index_year"),
            pl.col("index_month"),
            pl.col("index_dow"),
            pl.col("days_to_right_censor"),
            pl.col("index_diagnosis_key"),
            pl.col("index_diagnosis_value"),
            pl.col("index_diagnosis_name"),
            pl.col("index_diagnosis_subcategory"),
            pl.col("index_is_clearly_cardiac_candidate"),
            pl.col("index_encounter_type"),
            pl.col("index_visit_type"),
            pl.col("index_department_key"),
            pl.col("index_department_name"),
            pl.col("index_department_specialty"),
            pl.col("index_department_type"),
            pl.col("index_department_census_tract"),
            pl.col("index_is_ed_visit"),
            pl.col("index_is_urgent_care"),
            pl.col("index_is_primary_care"),
            pl.col("index_is_cardiology"),
            pl.col("index_is_imaging"),
            pl.col("index_resulted_in_admission"),
            pl.col("index_admission_source"),
            pl.col("index_length_of_stay_hours"),
            pl.col("index_attending_provider_key"),
            pl.col("index_attending_specialty"),
            pl.col("index_attending_type"),
            pl.col("PatientBirthYearBin").cast(pl.Int64, strict=False).alias("patient_birth_year_bin"),
            pl.col("patient_age_bin_at_index"),
            pl.col("patient_age_group"),
            pl.col("SexAssignedAtBirth").alias("sex_assigned_at_birth"),
            pl.col("FirstRace").alias("first_race"),
            pl.col("OmbRace").alias("omb_race"),
            pl.col("OmbEthnicity").alias("omb_ethnicity"),
            pl.col("SmokingStatus").alias("smoking_status"),
            pl.col("smoking_status_clean"),
            pl.col("MyChartStatus").alias("mychart_status"),
            pl.col("mychart_activated"),
            pl.col("is_deceased"),
            pl.col("CensusBlockGroupFipsCode").cast(pl.Utf8, strict=False).alias("census_block_group_fips"),
            pl.col("census_block_has_location"),
            pl.col("census_block_population"),
            pl.col("is_rural_proxy"),
            pl.col("patient_same_county_as_index_department"),
            pl.col("patient_census_county_fips_5"),
            pl.col("patient_census_tract_geoid_11"),
            pl.col("index_department_census_county_fips_5"),
            pl.col("patient_home_zcta5"),
        ]
    )

    n_rows = int(out.height)
    null_rates: dict[str, float] = {}
    for c in out.columns:
        null_rates[c] = round(float(out[c].null_count()) / n_rows, 6) if n_rows else 0.0

    out.write_parquet(PHASE_C_GROUPS_ABCD_PARQUET)

    summary: dict[str, Any] = {
        "n_rows": n_rows,
        "n_columns": len(out.columns),
        "output_parquet": str(PHASE_C_GROUPS_ABCD_PARQUET),
        "null_rates": null_rates,
        "notes": {
            "patient_same_county_as_index_department": "TRUE when patient block-group county FIPS (first 5 of GEOID) equals department tract county FIPS; null if either side missing.",
            "patient_home_zcta5": "2020 ZCTA from spatial join of Tiger BG centroid to ZCTA cb (KS extract only); null if resources/ks_geoid12_zcta20.parquet missing or join miss.",
            "is_rural_proxy": "Kansas (county FIPS5 startswith 20): TRUE outside KS_URBAN_METRO_COUNTY_FIPS5 metro cores; FALSE in those counties. Other states: TRUE when census_block_population <= RURAL_SMALL_BLOCKGROUP_POP_MAX; else null if population unknown.",
            "approx_age_years": "index_year - PatientBirthYearBin when bin in [1900, index_year]; else null for age bins.",
        },
    }
    PHASE_C_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def phase_e() -> dict[str, Any]:
    """
    Group E: 180-day pre-index encounter history (DuckDB over full encounters CSV).
    Requires Phase C parquet (patient_key, index_date).
    """
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    if not PHASE_C_GROUPS_ABCD_PARQUET.exists():
        raise FileNotFoundError(f"Missing {PHASE_C_GROUPS_ABCD_PARQUET}; run --phase C first.")

    ncpu = max(1, __import__("os").cpu_count() or 4)
    con = duckdb.connect(database=":memory:")
    con.execute(f"PRAGMA threads={ncpu}")

    enc_path = str(CSV_ENCOUNTER).replace("'", "''")
    dep_path = str(CSV_DEPARTMENT).replace("'", "''")
    dx_path = str(CSV_DIAGNOSIS).replace("'", "''")
    cp = str(PHASE_C_GROUPS_ABCD_PARQUET).replace("'", "''")
    rk = str(R07_KEYS_PARQUET).replace("'", "''")
    out_pq = str(PHASE_E_PRIOR_180D_PARQUET).replace("'", "''")
    lb = int(PRE_INDEX_LOOKBACK_DAYS)

    dxv_sql = "COALESCE(CAST(dxv AS VARCHAR), '')"
    ed_cond = (
        "("
        + _duck_instr_lower_or("CAST(COALESCE(enc_type, '') AS VARCHAR)", KEYWORD_ED_TYPE)
        + " OR "
        + _duck_instr_lower_or("CAST(COALESCE(dep_spec, '') AS VARCHAR)", KEYWORD_ED_TYPE)
        + ")"
    )
    cardio_visit_cond = _duck_instr_lower_or("CAST(COALESCE(dep_spec, '') AS VARCHAR)", KEYWORD_CARDIOLOGY)
    cardiac_prior = (
        "("
        + _duck_starts_upper_or(dxv_sql, OUTCOME_ISCHEMIC_PREFIXES)
        + " OR "
        + _duck_starts_upper_or(dxv_sql, HF_PREFIXES)
        + " OR "
        + _duck_starts_upper_or(dxv_sql, AF_PREFIXES)
        + ")"
    )
    htn_cond = _duck_starts_upper_or(dxv_sql, HTN_PREFIXES)
    dm_cond = _duck_starts_upper_or(dxv_sql, DM_PREFIXES)
    copd_cond = _duck_starts_upper_or(dxv_sql, COPD_PREFIXES)
    anx_cond = _duck_starts_upper_or(dxv_sql, ANXIETY_PREFIXES)
    r07_key_match = f"TRY_CAST(dxk AS BIGINT) IN (SELECT diagnosis_key FROM read_parquet('{rk}'))"

    date_expr = DUCK_ENCOUNTER_DATE_SQL.strip()

    sql = f"""
    COPY (
      WITH cohort_e AS (
        SELECT patient_key, CAST(index_date AS DATE) AS index_date, index_encounter_key
        FROM read_parquet('{cp}')
      ),
      dx_one AS (
        SELECT
          TRY_CAST("DiagnosisKey" AS BIGINT) AS dk,
          ANY_VALUE(CAST("DiagnosisValue" AS VARCHAR)) AS dxv
        FROM read_csv_auto('{dx_path}', header=true, sample_size=-1)
        GROUP BY 1
      ),
      v_enc AS (
        SELECT
          TRY_CAST(e."PatientDurableKey" AS BIGINT) AS pk,
          TRY_CAST(e."EncounterKey" AS BIGINT) AS ek,
          TRY_CAST(e."PrimaryDiagnosisKey" AS BIGINT) AS dxk,
          TRY_CAST(e."DepartmentKey" AS BIGINT) AS depk,
          ({date_expr}) AS enc_date,
          CAST(e."Type" AS VARCHAR) AS enc_type
        FROM read_csv_auto('{enc_path}', header=true, sample_size=-1) e
        WHERE TRY_CAST(e."PatientDurableKey" AS BIGINT) IS NOT NULL
      ),
      prior AS (
        SELECT
          b.pk AS patient_key,
          b.ek,
          b.dxk,
          b.enc_date,
          b.enc_type,
          CAST(COALESCE(dep."DepartmentSpecialty", '') AS VARCHAR) AS dep_spec,
          dx.dxv AS dxv
        FROM v_enc b
        INNER JOIN cohort_e c ON b.pk = c.patient_key
        LEFT JOIN read_csv_auto('{dep_path}', header=true, sample_size=-1) dep
          ON b.depk = TRY_CAST(dep."DepartmentKey" AS BIGINT)
        LEFT JOIN dx_one dx ON b.dxk = dx.dk
        WHERE b.enc_date IS NOT NULL
          AND b.enc_date < c.index_date
          AND b.enc_date >= c.index_date - INTERVAL {lb} DAY
      ),
      agg AS (
        SELECT
          patient_key,
          COUNT(DISTINCT ek)::BIGINT AS n_encounters_prior_180d,
          SUM(CASE WHEN {ed_cond} THEN 1 ELSE 0 END)::BIGINT AS n_ed_visits_prior_180d,
          SUM(CASE WHEN {cardio_visit_cond} THEN 1 ELSE 0 END)::BIGINT AS n_cardiology_visits_prior_180d,
          COALESCE(BOOL_OR({cardiac_prior}), FALSE) AS had_prior_cardiac_dx,
          COALESCE(BOOL_OR({r07_key_match}), FALSE) AS had_prior_chest_pain,
          COALESCE(BOOL_OR({htn_cond}), FALSE) AS had_prior_hypertension_dx,
          COALESCE(BOOL_OR({dm_cond}), FALSE) AS had_prior_diabetes_dx,
          COALESCE(BOOL_OR({copd_cond}), FALSE) AS had_prior_copd_dx,
          COALESCE(BOOL_OR({anx_cond}), FALSE) AS had_prior_anxiety_dx
        FROM prior
        GROUP BY patient_key
      )
      SELECT
        c.patient_key,
        COALESCE(a.n_encounters_prior_180d, 0)::BIGINT AS n_encounters_prior_180d,
        COALESCE(a.n_ed_visits_prior_180d, 0)::BIGINT AS n_ed_visits_prior_180d,
        COALESCE(a.n_cardiology_visits_prior_180d, 0)::BIGINT AS n_cardiology_visits_prior_180d,
        COALESCE(a.had_prior_cardiac_dx, FALSE) AS had_prior_cardiac_dx,
        COALESCE(a.had_prior_chest_pain, FALSE) AS had_prior_chest_pain,
        COALESCE(a.had_prior_hypertension_dx, FALSE) AS had_prior_hypertension_dx,
        COALESCE(a.had_prior_diabetes_dx, FALSE) AS had_prior_diabetes_dx,
        COALESCE(a.had_prior_copd_dx, FALSE) AS had_prior_copd_dx,
        COALESCE(a.had_prior_anxiety_dx, FALSE) AS had_prior_anxiety_dx
      FROM cohort_e c
      LEFT JOIN agg a ON c.patient_key = a.patient_key
    ) TO '{out_pq}' (FORMAT PARQUET)
    """
    con.execute(sql)

    sanity = con.execute(
        f"""
        SELECT
          COUNT(*) AS n_rows,
          SUM(CASE WHEN had_prior_chest_pain THEN 1 ELSE 0 END)::BIGINT AS n_patients_prior_r07_primary
        FROM read_parquet('{out_pq}')
        """
    ).fetchone()
    n_rows = int(sanity[0] or 0)
    n_prior_r07 = int(sanity[1] or 0)

    pf = pl.read_parquet(PHASE_E_PRIOR_180D_PARQUET)
    null_rates = {c: round(float(pf[c].null_count()) / n_rows, 6) for c in pf.columns} if n_rows else {}

    dist = con.execute(
        f"""
        SELECT
          quantile_cont(n_encounters_prior_180d, 0.5) AS p50_enc,
          quantile_cont(n_encounters_prior_180d, 0.9) AS p90_enc,
          MAX(n_encounters_prior_180d) AS max_enc
        FROM read_parquet('{out_pq}')
        """
    ).fetchone()

    summary: dict[str, Any] = {
        "n_rows": n_rows,
        "output_parquet": str(PHASE_E_PRIOR_180D_PARQUET),
        "pre_index_window_days": lb,
        "window_rule": "enc_date >= index_date - 180 days AND enc_date < index_date (index day excluded)",
        "sanity_had_prior_chest_pain_true_count": n_prior_r07,
        "null_rates": null_rates,
        "n_encounters_prior_180d_distribution": {
            "p50": float(dist[0]) if dist[0] is not None else None,
            "p90": float(dist[1]) if dist[1] is not None else None,
            "max": float(dist[2]) if dist[2] is not None else None,
        },
    }
    PHASE_E_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    con.close()
    return summary


def phase_f() -> dict[str, Any]:
    """
    Group F: 90-day post-index follow-up (day after index through index+90), pathway flags,
    sequence (pipe-delimited, max 10), and terminal_state (Phase 3 priority rules).
    """
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    if not PHASE_C_GROUPS_ABCD_PARQUET.exists():
        raise FileNotFoundError(f"Missing {PHASE_C_GROUPS_ABCD_PARQUET}; run --phase C first.")
    if not R07_KEYS_PARQUET.exists():
        raise FileNotFoundError(f"Missing {R07_KEYS_PARQUET}; run --phase B first.")

    ncpu = max(1, __import__("os").cpu_count() or 4)
    con = duckdb.connect(database=":memory:")
    con.execute(f"PRAGMA threads={ncpu}")

    enc_path = str(CSV_ENCOUNTER).replace("'", "''")
    dep_path = str(CSV_DEPARTMENT).replace("'", "''")
    cp = str(PHASE_C_GROUPS_ABCD_PARQUET).replace("'", "''")
    fp_win = str(PHASE_F_FOLLOW_WINDOW_PARQUET).replace("'", "''")
    fdays = int(POST_INDEX_FOLLOW_DAYS)
    date_expr = DUCK_ENCOUNTER_DATE_SQL.strip()

    con.execute(
        f"""
        COPY (
          WITH cohort AS (
            SELECT patient_key, CAST(index_date AS DATE) AS index_date, index_encounter_key
            FROM read_parquet('{cp}')
          ),
          v_enc AS (
            SELECT
              TRY_CAST(e."PatientDurableKey" AS BIGINT) AS pk,
              TRY_CAST(e."EncounterKey" AS BIGINT) AS encounter_key,
              TRY_CAST(e."PrimaryDiagnosisKey" AS BIGINT) AS primary_diagnosis_key,
              TRY_CAST(e."DepartmentKey" AS BIGINT) AS department_key,
              ({date_expr}) AS enc_date,
              CAST(e."Type" AS VARCHAR) AS encounter_type,
              CAST(e."VisitType" AS VARCHAR) AS visit_type,
              CAST(e."VisitTypeDescription" AS VARCHAR) AS visit_type_description,
              TRY_CAST(e."IsEdVisit" AS BIGINT) AS is_ed_visit,
              TRY_CAST(e."IsHospitalAdmission" AS BIGINT) AS is_hospital_admission,
              TRY_CAST(e."IsInpatientAdmission" AS BIGINT) AS is_inpatient_admission,
              CAST(e."AdmissionInstant" AS VARCHAR) AS admission_instant
            FROM read_csv_auto('{enc_path}', header=true, sample_size=-1) e
            WHERE TRY_CAST(e."PatientDurableKey" AS BIGINT) IS NOT NULL
          )
          SELECT
            c.patient_key,
            c.index_date,
            c.index_encounter_key,
            b.encounter_key,
            b.enc_date,
            b.primary_diagnosis_key,
            b.encounter_type,
            b.visit_type,
            b.visit_type_description,
            b.is_ed_visit,
            b.is_hospital_admission,
            b.is_inpatient_admission,
            b.admission_instant,
            CAST(COALESCE(dep."DepartmentSpecialty", '') AS VARCHAR) AS department_specialty,
            CAST(COALESCE(dep."DepartmentName", '') AS VARCHAR) AS department_name
          FROM v_enc b
          INNER JOIN cohort c ON b.pk = c.patient_key
          LEFT JOIN read_csv_auto('{dep_path}', header=true, sample_size=-1) dep
            ON b.department_key = TRY_CAST(dep."DepartmentKey" AS BIGINT)
          WHERE b.enc_date IS NOT NULL
            AND b.enc_date > c.index_date
            AND b.enc_date <= c.index_date + INTERVAL {fdays} DAY
            AND b.encounter_key <> c.index_encounter_key
        ) TO '{fp_win}' (FORMAT PARQUET)
        """
    )
    con.close()

    cardiac_keys = load_diagnosis_keys_for_prefixes(("I20", "I21", "I22", "I23", "I24", "I25", "I50"))
    r07_keys = pl.read_parquet(R07_KEYS_PARQUET)["diagnosis_key"].cast(pl.Int64).unique().to_list()

    follow = pl.read_parquet(PHASE_F_FOLLOW_WINDOW_PARQUET)
    follow = follow.with_columns(
        [
            pl.col("is_ed_visit").fill_null(0).cast(pl.Int64),
            pl.col("is_hospital_admission").fill_null(0).cast(pl.Int64),
            pl.col("is_inpatient_admission").fill_null(0).cast(pl.Int64),
            pathway_event_expr(cardiac_keys, r07_keys).alias("pathway_event"),
            user_cardiology_visit_expr().alias("_f_cardio"),
            user_stress_test_expr().alias("_f_stress"),
            user_cath_expr().alias("_f_cath"),
            (user_ed_like_expr() & pl.col("primary_diagnosis_key").is_in(pl.lit(r07_keys))).alias("_f_ed_r07"),
            user_primary_care_expr().alias("_f_pcp"),
            (
                pl.col("admission_instant").is_not_null()
                & (pl.col("admission_instant").str.strip_chars() != "")
            ).alias("_f_admit"),
            (
                (
                    (pl.col("is_hospital_admission") == 1)
                    | (pl.col("is_inpatient_admission") == 1)
                    | pl.col("encounter_type")
                    .fill_null("")
                    .str.to_lowercase()
                    .str.contains("hospital encounter")
                )
                & pl.col("primary_diagnosis_key").is_in(pl.lit(cardiac_keys))
            ).alias("_f_cardiac_admit"),
        ]
    ).with_columns(
        (pl.col("enc_date") - pl.col("index_date")).dt.total_days().cast(pl.Int32).alias("days_since_index"),
    )

    agg = follow.group_by("patient_key").agg(
        [
            pl.len().alias("n_followup_encounters_90d"),
            pl.col("days_since_index").min().alias("days_to_first_followup"),
            pl.col("_f_cardio").any().alias("had_cardiology_visit_90d"),
            pl.col("days_since_index").filter(pl.col("_f_cardio")).min().alias("days_to_first_cardiology"),
            pl.col("_f_stress").any().alias("had_stress_test_90d"),
            pl.col("days_since_index").filter(pl.col("_f_stress")).min().alias("days_to_first_stress_test"),
            pl.col("_f_cath").any().alias("had_cath_90d"),
            pl.col("days_since_index").filter(pl.col("_f_cath")).min().alias("days_to_first_cath"),
            pl.col("_f_ed_r07").any().alias("had_ed_revisit_chest_pain_90d"),
            pl.col("_f_ed_r07").cast(pl.UInt32).sum().alias("n_ed_revisits_90d"),
            pl.col("_f_admit").any().alias("had_hospital_admission_90d"),
            (pl.col("_f_cardiac_admit") & pl.col("_f_admit")).any().alias("had_cardiac_admission_90d"),
            pl.col("_f_pcp").any().alias("had_primary_care_followup_90d"),
            pl.col("days_since_index").filter(pl.col("_f_pcp")).min().alias("days_to_first_primary_care"),
        ]
    )

    meaningful = follow.filter(pl.col("pathway_event") != "other_or_unclassified").sort(
        ["patient_key", "enc_date", "encounter_key"]
    )
    seq_df = meaningful.group_by("patient_key").agg(
        pl.col("pathway_event").implode().alias("_ev_list"),
    )
    def _implode_to_sequence(cell: object) -> str:
        if cell is None:
            return ""
        if isinstance(cell, pl.Series):
            return pathway_sequence_from_events(cell.to_list())
        return pathway_sequence_from_events(list(cell))

    seq_df = seq_df.with_columns(
        pl.col("_ev_list")
        .map_elements(_implode_to_sequence, return_dtype=pl.Utf8)
        .alias("pathway_sequence"),
    ).drop("_ev_list")

    terminal_raw = (
        meaningful.join(PATHWAY_PRIORITY, on="pathway_event", how="left")
        .sort(["patient_key", "_prio", "enc_date"], descending=[False, True, False])
        .group_by("patient_key")
        .agg(pl.col("pathway_event").first().alias("_term"))
    )
    terminal_raw = terminal_raw.with_columns(
        pl.col("_term").map_elements(terminal_display_name, return_dtype=pl.Utf8).alias("terminal_state"),
    ).drop("_term")

    cohort_keys = pl.read_parquet(PHASE_C_GROUPS_ABCD_PARQUET).select("patient_key").unique()
    out = (
        cohort_keys.join(agg, on="patient_key", how="left")
        .join(seq_df, on="patient_key", how="left")
        .join(terminal_raw, on="patient_key", how="left")
    )

    bools = [
        "had_cardiology_visit_90d",
        "had_stress_test_90d",
        "had_cath_90d",
        "had_ed_revisit_chest_pain_90d",
        "had_hospital_admission_90d",
        "had_cardiac_admission_90d",
        "had_primary_care_followup_90d",
    ]
    out = out.with_columns([pl.col(c).fill_null(False) for c in bools])
    out = out.with_columns(
        [
            pl.col("n_followup_encounters_90d").fill_null(0).cast(pl.Int64),
            pl.col("n_ed_revisits_90d").fill_null(0).cast(pl.Int64),
            pl.col("terminal_state").fill_null("no_follow_up_events"),
            pl.col("pathway_sequence").fill_null(""),
        ]
    )
    out = out.with_columns(
        (
            pl.col("had_cardiology_visit_90d")
            | pl.col("had_stress_test_90d")
            | pl.col("had_cath_90d")
            | pl.col("had_ed_revisit_chest_pain_90d")
            | pl.col("had_hospital_admission_90d")
            | pl.col("had_cardiac_admission_90d")
            | pl.col("had_primary_care_followup_90d")
        ).alias("had_any_followup_event")
    )

    out = out.select(
        [
            "patient_key",
            "n_followup_encounters_90d",
            "days_to_first_followup",
            "had_cardiology_visit_90d",
            "days_to_first_cardiology",
            "had_stress_test_90d",
            "days_to_first_stress_test",
            "had_cath_90d",
            "days_to_first_cath",
            "had_ed_revisit_chest_pain_90d",
            "n_ed_revisits_90d",
            "had_hospital_admission_90d",
            "had_cardiac_admission_90d",
            "had_primary_care_followup_90d",
            "days_to_first_primary_care",
            "had_any_followup_event",
            "pathway_sequence",
            "terminal_state",
        ]
    )

    out.write_parquet(PHASE_F_90D_PARQUET)

    n_rows = int(out.height)
    null_rates = {c: round(float(out[c].null_count()) / n_rows, 6) for c in out.columns} if n_rows else {}
    vc = out.group_by("terminal_state").len().sort("len", descending=True)
    terminal_counts = {str(k): int(v) for k, v in zip(vc["terminal_state"], vc["len"])}

    summary: dict[str, Any] = {
        "n_rows": n_rows,
        "follow_window_days": fdays,
        "window_rule": "enc_date > index_date AND enc_date <= index_date + 90 days; index encounter excluded",
        "output_parquet": str(PHASE_F_90D_PARQUET),
        "follow_encounters_parquet": str(PHASE_F_FOLLOW_WINDOW_PARQUET),
        "terminal_state_counts": terminal_counts,
        "null_rates": null_rates,
        "notes": {
            "pathway_sequence": "Chronological meaningful Phase-3 events (non-other), slug-mapped, consecutive duplicates collapsed, max 10, pipe-delimited.",
            "terminal_state": "Highest-priority pathway_event among meaningful visits (Phase 3); ed_revisit_chest_pain displayed as ed_revisit_only.",
        },
    }
    PHASE_F_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def phase_g() -> dict[str, Any]:
    return phase_g_assemble.run_phase_g()


def _print_phase_g_summary(summary: dict[str, Any]) -> None:
    phase_g_assemble.print_phase_g_summary(summary)


def _print_phase_f_summary(summary: dict[str, Any]) -> None:
    print("Phase F — 90d follow-up pathways (aggregates only)")
    print("rows:", f"{summary['n_rows']:,}")
    print("parquet:", summary["output_parquet"])
    print("window:", summary.get("window_rule"))
    print("\nterminal_state_counts:")
    for k, v in sorted(summary.get("terminal_state_counts", {}).items(), key=lambda x: -x[1]):
        print(f"  {k}: {v:,}")
    print("\nNull rates (days_to_* null when no matching event):")
    for col, rate in sorted(summary["null_rates"].items(), key=lambda x: (-x[1], x[0])):
        print(f"  {col}: {rate:.4%}")
    print("Full JSON:", str(PHASE_F_SUMMARY_JSON))


def _print_phase_e_summary(summary: dict[str, Any]) -> None:
    print("Phase E — pre-index 180d history (aggregates only)")
    print("rows:", f"{summary['n_rows']:,}")
    print("parquet:", summary["output_parquet"])
    print("window:", summary.get("window_rule"))
    print("sanity had_prior_chest_pain true count:", f"{summary.get('sanity_had_prior_chest_pain_true_count', 0):,}")
    print("n_encounters_prior_180d p50/p90/max:", summary.get("n_encounters_prior_180d_distribution", {}))
    print("\nNull rates:")
    for col, rate in sorted(summary["null_rates"].items(), key=lambda x: (-x[1], x[0])):
        print(f"  {col}: {rate:.4%}")
    print("Full JSON:", str(PHASE_E_SUMMARY_JSON))


def _print_phase_c_summary(summary: dict[str, Any]) -> None:
    print("Phase C — groups A–D (aggregates only)")
    print("rows:", f"{summary['n_rows']:,}", "columns:", summary["n_columns"])
    print("parquet:", summary["output_parquet"])
    print("\nNull rate (fraction of rows with null) by column:")
    for col, rate in sorted(summary["null_rates"].items(), key=lambda x: (-x[1], x[0])):
        print(f"  {col}: {rate:.4%}")
    print("\nNotes:", summary.get("notes", {}))
    print("Full JSON:", str(PHASE_C_SUMMARY_JSON))


def _print_phase_b_summary(summary: dict[str, Any]) -> None:
    print("Phase B — R07 keys and index encounters (aggregates only)")
    print("left_censor_inclusive:", summary["left_censor_inclusive"])
    print("right_censor_index_last_inclusive:", summary["right_censor_index_last_inclusive"])
    print("\nFilter steps / counts:")
    for k, v in summary["filter_steps"].items():
        print(f"  {k}: {v:,}")
    print("\nParquet cohort rows:", f"{summary['parquet_rows_written']:,}")
    print("Summary JSON:", str(PHASE_B_SUMMARY_JSON))
    print("Index parquet:", str(PHASE_B_INDEX_PARQUET))
    print("R07 keys parquet:", str(R07_KEYS_PARQUET))


def _print_phase_a_summary(summary: dict[str, Any]) -> None:
    print("Phase A — source validation (aggregates only)")
    print("data_dir:", summary["data_dir"])
    print("\nRow counts:")
    for k, v in summary["row_counts"].items():
        print(f"  {k}: {v:,}")
    print("\nEncounter-grain join integrity (counts of problematic rows):")
    for k, v in summary["join_integrity_encounter_grain"].items():
        print(f"  {k}: {v:,}")
    print("\nPatient key overlap (distinct keys):")
    for k, v in summary["patient_key_overlap"].items():
        print(f"  {k}: {v:,}")
    print("\nDiagnosis table cardinality:")
    for k, v in summary["diagnosis_cardinality"].items():
        print(f"  {k}: {v:,}")
    print("\nDimension duplicate row totals (0 expected):")
    for k, v in summary["dimension_duplicate_rows"].items():
        print(f"  {k}: {v:,}")
    print("\nSchemas written to:", str(INTERMEDIATE_DIR / "phase_a_summary.json"))
    print("Per-file columns + dtypes: see JSON key 'schemas' (no data rows).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build cohort_analysis_dataset (phased).")
    parser.add_argument(
        "--phase",
        choices=["A", "B", "C", "D", "E", "F", "G", "all"],
        default="A",
        help="Pipeline phase to run (A–C, E–G implemented; D reserved).",
    )
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)

    if args.phase == "A":
        _print_phase_a_summary(phase_a())
    elif args.phase == "B":
        _print_phase_b_summary(phase_b())
    elif args.phase == "C":
        _print_phase_c_summary(phase_c())
    elif args.phase == "E":
        _print_phase_e_summary(phase_e())
    elif args.phase == "F":
        _print_phase_f_summary(phase_f())
    elif args.phase == "G":
        _print_phase_g_summary(phase_g())
    elif args.phase == "all":
        _print_phase_a_summary(phase_a())
        _print_phase_b_summary(phase_b())
        _print_phase_c_summary(phase_c())
        _print_phase_e_summary(phase_e())
        _print_phase_f_summary(phase_f())
        _print_phase_g_summary(phase_g())
    else:
        raise SystemExit(f"Phase {args.phase} is not implemented yet. Run with --phase A, B, C, E, F, G, or all.")


if __name__ == "__main__":
    main()
