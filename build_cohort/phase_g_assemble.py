"""
Phase G: outcomes (90d dx), SDOH (+/-90d), quality flags, final CSV/parquet.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from .cohort_config import (
    AF_PREFIXES,
    CSV_DIAGNOSIS,
    CSV_ENCOUNTER,
    CSV_SDOH,
    DUCK_ENCOUNTER_DATE_SQL,
    FOLLOWUP_END_ANCHOR,
    HF_PREFIXES,
    INTERMEDIATE_DIR,
    MI_PREFIXES,
    OUTPUT_COHORT_CSV,
    OUTPUT_COHORT_PARQUET,
    OUTCOME_ISCHEMIC_PREFIXES,
    PHASE_C_GROUPS_ABCD_PARQUET,
    PHASE_E_PRIOR_180D_PARQUET,
    PHASE_F_90D_PARQUET,
    PHASE_G_SUMMARY_JSON,
    POST_INDEX_FOLLOW_DAYS,
    SDOH_DOMAINS,
    sdoh_answer_positive,
    sdoh_slug_from_raw,
)
from .column_order import COHORT_DATASET_COLUMN_ORDER


def run_phase_g() -> dict[str, Any]:
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    for p in (PHASE_C_GROUPS_ABCD_PARQUET, PHASE_E_PRIOR_180D_PARQUET, PHASE_F_90D_PARQUET):
        if not p.exists():
            raise FileNotFoundError(f"Missing required artifact: {p}")

    ncpu = max(1, __import__("os").cpu_count() or 4)
    cp = str(PHASE_C_GROUPS_ABCD_PARQUET).replace("'", "''")
    enc_path = str(CSV_ENCOUNTER).replace("'", "''")
    dx_path = str(CSV_DIAGNOSIS).replace("'", "''")
    sdoh_path = str(CSV_SDOH).replace("'", "''")
    fdays = int(POST_INDEX_FOLLOW_DAYS)
    out_dx_pq = str((INTERMEDIATE_DIR / "phase_g_outcomes_dx.parquet").resolve()).replace("'", "''")
    sdoh_long_pq = str((INTERMEDIATE_DIR / "phase_g_sdoh_long.parquet").resolve()).replace("'", "''")

    date_expr = DUCK_ENCOUNTER_DATE_SQL.strip()

    expr_primary = "(" + " OR ".join(
        [f"starts_with(upper(COALESCE(f.dxv, '')), '{p.upper()}')" for p in OUTCOME_ISCHEMIC_PREFIXES]
    ) + ")"
    expr_mi = "(" + " OR ".join(
        [f"starts_with(upper(COALESCE(f.dxv, '')), '{p.upper()}')" for p in MI_PREFIXES]
    ) + ")"
    expr_hf = "(" + " OR ".join(
        [f"starts_with(upper(COALESCE(f.dxv, '')), '{p.upper()}')" for p in HF_PREFIXES]
    ) + ")"
    expr_af = "(" + " OR ".join(
        [f"starts_with(upper(COALESCE(f.dxv, '')), '{p.upper()}')" for p in AF_PREFIXES]
    ) + ")"
    expr_any = f"(({expr_primary}) OR ({expr_hf}) OR ({expr_af}))"

    con = duckdb.connect(database=":memory:")
    con.execute(f"PRAGMA threads={ncpu}")
    con.execute(
        f"""
        COPY (
          WITH cohort AS (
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
              TRY_CAST(e."EncounterKey" AS BIGINT) AS encounter_key,
              TRY_CAST(e."PrimaryDiagnosisKey" AS BIGINT) AS dxk,
              ({date_expr}) AS enc_date
            FROM read_csv_auto('{enc_path}', header=true, sample_size=-1) e
            WHERE TRY_CAST(e."PatientDurableKey" AS BIGINT) IS NOT NULL
          ),
          follow AS (
            SELECT
              c.patient_key,
              dx.dxv AS dxv
            FROM v_enc b
            INNER JOIN cohort c ON b.pk = c.patient_key
            LEFT JOIN dx_one dx ON b.dxk = dx.dk
            WHERE b.enc_date IS NOT NULL
              AND b.enc_date > c.index_date
              AND b.enc_date <= c.index_date + INTERVAL {fdays} DAY
              AND b.encounter_key <> c.index_encounter_key
          )
          SELECT
            c.patient_key,
            COALESCE(BOOL_OR({expr_primary}), FALSE) AS outcome_primary_cardiac_dx_90d,
            COALESCE(BOOL_OR({expr_mi}), FALSE) AS outcome_mi_90d,
            COALESCE(BOOL_OR({expr_any}), FALSE) AS outcome_any_cardiac_dx_90d
          FROM cohort c
          LEFT JOIN follow f ON c.patient_key = f.patient_key
          GROUP BY c.patient_key
        ) TO '{out_dx_pq}' (FORMAT PARQUET)
        """
    )

    con.execute(
        f"""
        COPY (
          WITH cohort AS (
            SELECT patient_key, CAST(index_date AS DATE) AS index_date
            FROM read_parquet('{cp}')
          ),
          v_enc AS (
            SELECT
              TRY_CAST(e."EncounterKey" AS BIGINT) AS ek,
              TRY_CAST(e."PatientDurableKey" AS BIGINT) AS pk,
              ({date_expr}) AS enc_date
            FROM read_csv_auto('{enc_path}', header=true, sample_size=-1) e
          ),
          sd AS (
            SELECT
              TRY_CAST("EncounterKey" AS BIGINT) AS ek,
              TRY_CAST("PatientDurableKey" AS BIGINT) AS pk,
              CAST("Domain" AS VARCHAR) AS domain_raw,
              CAST("AnswerText" AS VARCHAR) AS answer_text,
              CAST("DisplayName" AS VARCHAR) AS display_name
            FROM read_csv_auto('{sdoh_path}', header=true, sample_size=-1)
          )
          SELECT
            s.pk AS patient_key,
            s.domain_raw,
            s.answer_text,
            s.display_name
          FROM sd s
          INNER JOIN v_enc e ON s.ek = e.ek AND s.pk = e.pk
          INNER JOIN cohort c ON s.pk = c.patient_key
          WHERE e.enc_date IS NOT NULL
            AND abs(date_diff('day', e.enc_date, c.index_date)) <= 90
        ) TO '{sdoh_long_pq}' (FORMAT PARQUET)
        """
    )
    con.close()

    outcomes_dx = pl.read_parquet(INTERMEDIATE_DIR / "phase_g_outcomes_dx.parquet")
    c = pl.read_parquet(PHASE_C_GROUPS_ABCD_PARQUET)
    e = pl.read_parquet(PHASE_E_PRIOR_180D_PARQUET)
    f = pl.read_parquet(PHASE_F_90D_PARQUET)

    merged = c.join(e, on="patient_key", how="left").join(f, on="patient_key", how="left").join(
        outcomes_dx, on="patient_key", how="left"
    )

    merged = merged.with_columns(
        (
            pl.col("had_stress_test_90d").fill_null(False)
            | pl.col("had_cath_90d").fill_null(False)
            | pl.col("had_cardiology_visit_90d").fill_null(False)
        ).alias("outcome_received_cardiac_workup"),
        pl.col("outcome_primary_cardiac_dx_90d").fill_null(False),
        pl.col("outcome_mi_90d").fill_null(False),
        pl.col("outcome_any_cardiac_dx_90d").fill_null(False),
        pl.col("is_deceased").fill_null(False).alias("outcome_death_within_year_of_index"),
    )

    sl = pl.read_parquet(INTERMEDIATE_DIR / "phase_g_sdoh_long.parquet")
    sl = sl.with_columns(
        pl.col("domain_raw").map_elements(sdoh_slug_from_raw, return_dtype=pl.Utf8).alias("slug"),
    ).filter(pl.col("slug").is_not_null() & pl.col("slug").is_in(list(SDOH_DOMAINS)))

    sl = sl.with_columns(
        pl.struct(["slug", "answer_text", "display_name"])
        .map_elements(
            lambda r: sdoh_answer_positive(str(r["slug"]), r["answer_text"], r["display_name"])
            if r["slug"] is not None
            else False,
            return_dtype=pl.Boolean,
        )
        .alias("pos"),
    )

    agg_sdoh = sl.group_by(["patient_key", "slug"]).agg(
        pl.len().alias("_n"),
        pl.col("pos").any().alias("positive"),
    )

    wide = merged
    for d in SDOH_DOMAINS:
        sub = agg_sdoh.filter(pl.col("slug") == d).select(
            "patient_key",
            pl.lit(True).alias(f"sdoh_{d}_asked"),
            pl.col("positive").alias(f"sdoh_{d}_positive"),
        )
        wide = wide.join(sub, on="patient_key", how="left")

    for d in SDOH_DOMAINS:
        wide = wide.with_columns(
            [
                pl.col(f"sdoh_{d}_asked").fill_null(False),
                pl.col(f"sdoh_{d}_positive").fill_null(False),
            ]
        )

    asked_cols = [f"sdoh_{d}_asked" for d in SDOH_DOMAINS]
    pos_cols = [f"sdoh_{d}_positive" for d in SDOH_DOMAINS]
    wide = wide.with_columns(
        pl.any_horizontal(*[pl.col(c) for c in asked_cols]).alias("sdoh_any_screened"),
        pl.any_horizontal(*[pl.col(c) for c in pos_cols]).alias("sdoh_any_positive"),
    )

    sex = pl.col("sex_assigned_at_birth").fill_null("").str.to_lowercase()
    wide = wide.with_columns(
        (sex.eq("") | sex.str.contains("unspecified") | sex.str.contains("unknown")).alias("flag_missing_sex"),
        (
            (~pl.col("census_block_has_location").fill_null(False))
            | pl.col("census_block_group_fips").is_null()
            | (pl.col("census_block_group_fips").cast(pl.Utf8).str.strip_chars() == "")
        ).alias("flag_missing_census"),
        (
            pl.col("index_department_key").is_null()
            | pl.col("index_department_name").is_null()
            | (pl.col("index_department_name").cast(pl.Utf8).str.strip_chars() == "")
        ).alias("flag_missing_department"),
        (
            (pl.col("index_date").cast(pl.Date) + pl.duration(days=90)) > pl.lit(FOLLOWUP_END_ANCHOR)
        ).alias("flag_right_censored_lite"),
    )

    missing = set(COHORT_DATASET_COLUMN_ORDER) - set(wide.columns)
    if missing:
        raise ValueError(f"Final assembly missing columns: {sorted(missing)}")

    final = wide.select(list(COHORT_DATASET_COLUMN_ORDER))
    OUTPUT_COHORT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    final.write_parquet(OUTPUT_COHORT_PARQUET)
    final.write_csv(OUTPUT_COHORT_CSV)

    n_rows = int(final.height)
    null_rates = {c: round(float(final[c].null_count()) / n_rows, 6) for c in final.columns} if n_rows else {}
    dtypes = {c: str(final[c].dtype) for c in final.columns}

    summary: dict[str, Any] = {
        "n_rows": n_rows,
        "n_columns": len(final.columns),
        "output_parquet": str(OUTPUT_COHORT_PARQUET),
        "output_csv": str(OUTPUT_COHORT_CSV),
        "null_rates": null_rates,
        "dtypes": dtypes,
        "sdoh_window_days": 90,
        "outcome_dx_window": "Same 90d post-index window as Phase F (day after index through index+90).",
        "notes": {
            "outcome_death_within_year_of_index": "patients.csv has no year-of-death field; column equals is_deceased (VitalStatus-derived).",
            "sdoh_positive": "Heuristic rules in cohort_config.sdoh_answer_positive; see README Phase G.",
        },
    }
    PHASE_G_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def print_phase_g_summary(summary: dict[str, Any]) -> None:
    print("Phase G — final cohort dataset (aggregates only)")
    print("rows:", f"{summary['n_rows']:,}", "columns:", summary["n_columns"])
    print("parquet:", summary["output_parquet"])
    print("csv:", summary["output_csv"])
    print("\nTop null rates:")
    for col, rate in sorted(summary["null_rates"].items(), key=lambda x: (-x[1], x[0]))[:25]:
        print(f"  {col}: {rate:.4%}")
    print("\nFull column null rates + dtypes:", str(PHASE_G_SUMMARY_JSON))
