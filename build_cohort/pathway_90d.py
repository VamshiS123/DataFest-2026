"""
90-day post-index pathway classification (aligned with 03_pathway_mapping.py).

Expects follow-up encounter rows with snake_case columns from DuckDB export.
"""

from __future__ import annotations

import polars as pl

from .cohort_config import CATH_KEYWORDS, CSV_DIAGNOSIS, KEYWORD_CARDIOLOGY, STRESS_TEST_KEYWORDS


def load_diagnosis_keys_for_prefixes(prefixes: tuple[str, ...]) -> list[int]:
    dx = pl.read_csv(
        CSV_DIAGNOSIS,
        schema_overrides={"DiagnosisKey": pl.Float64},
        null_values="NA",
        infer_schema_length=5000,
    ).with_columns(pl.col("DiagnosisKey").cast(pl.Int64))
    expr = pl.lit(False)
    for p in prefixes:
        expr = expr | pl.col("DiagnosisValue").str.starts_with(p)
    return dx.filter(expr)["DiagnosisKey"].unique().to_list()


def pathway_event_expr(cardiac_keys: list[int], r07_keys: list[int]) -> pl.Expr:
    """Single mutually-exclusive pathway label per encounter (Phase 3 precedence)."""
    spec = pl.col("department_specialty").fill_null("").str.to_lowercase()
    vtype = pl.col("visit_type").fill_null("").str.to_lowercase()
    vdesc = pl.col("visit_type_description").fill_null("").str.to_lowercase()
    dname = pl.col("department_name").fill_null("").str.to_lowercase()
    typed = pl.col("encounter_type").fill_null("").str.to_lowercase()

    is_ed = pl.col("is_ed_visit") == 1
    is_inpatientish = (
        (pl.col("is_hospital_admission") == 1)
        | (pl.col("is_inpatient_admission") == 1)
        | typed.str.contains("hospital encounter")
    )

    cardiac_dx = pl.col("primary_diagnosis_key").is_in(pl.lit(cardiac_keys))

    cath = (
        spec.str.contains("cath")
        | vtype.str.contains("cath")
        | vdesc.str.contains("cath")
        | dname.str.contains("cath")
        | vdesc.str.contains("catheterization")
    )

    imaging = (
        vtype.str.contains("stress|echo|echocardi|nuclear|perfusion|muga|pet scan|spect")
        | vdesc.str.contains("stress|echo|echocardi|nuclear|perfusion|muga|pet scan|spect")
        | vtype.str.contains("ct ang|cta|angiograph")
        | vdesc.str.contains("ct ang|cta|angiograph")
        | vtype.str.contains("cardiac mri|cmr")
        | vdesc.str.contains("cardiac mri|cmr")
    )

    outpatientish = typed.str.contains("office|outpatient|initial consult|follow")

    cards_clinic = spec.str.contains("cardio") & outpatientish

    ed_cp = is_ed & pl.col("primary_diagnosis_key").is_in(pl.lit(r07_keys))

    inpatient_cardiac = is_inpatientish & cardiac_dx

    pcp = (
        spec.str.contains(
            "family medicine|internal medicine|primary care|general practice|family practice|hospitalist"
        )
        & (~spec.str.contains("cardio"))
    )

    return (
        pl.when(cath)
        .then(pl.lit("cardiac_catheterization"))
        .when(inpatient_cardiac)
        .then(pl.lit("hospital_admission_cardiac_dx"))
        .when(imaging)
        .then(pl.lit("stress_or_cardiac_imaging"))
        .when(cards_clinic)
        .then(pl.lit("cardiology_clinic"))
        .when(ed_cp)
        .then(pl.lit("ed_revisit_chest_pain"))
        .when(pcp)
        .then(pl.lit("primary_care_followup"))
        .otherwise(pl.lit("other_or_unclassified"))
    )


def _instr_lower_any(col: pl.Expr, needles: tuple[str, ...]) -> pl.Expr:
    s = col.fill_null("").str.to_lowercase()
    acc = pl.lit(False)
    for n in needles:
        acc = acc | s.str.contains(n, literal=True)
    return acc


def user_cardiology_visit_expr() -> pl.Expr:
    return _instr_lower_any(pl.col("department_specialty"), KEYWORD_CARDIOLOGY)


def user_stress_test_expr() -> pl.Expr:
    vt = pl.col("visit_type").fill_null("").str.to_lowercase()
    dn = pl.col("department_name").fill_null("").str.to_lowercase()
    acc = pl.lit(False)
    for n in STRESS_TEST_KEYWORDS:
        acc = acc | vt.str.contains(n, literal=True) | dn.str.contains(n, literal=True)
    return acc


def user_cath_expr() -> pl.Expr:
    vt = pl.col("visit_type").fill_null("").str.to_lowercase()
    dn = pl.col("department_name").fill_null("").str.to_lowercase()
    acc = pl.lit(False)
    for n in CATH_KEYWORDS:
        acc = acc | vt.str.contains(n, literal=True) | dn.str.contains(n, literal=True)
    return acc


def user_ed_like_expr() -> pl.Expr:
    return (pl.col("is_ed_visit") == 1) | _instr_lower_any(
        pl.col("encounter_type"), ("emergency", "e.d", "ed ")
    ) | _instr_lower_any(pl.col("department_specialty"), ("emergency",))


def user_primary_care_expr() -> pl.Expr:
    spec = pl.col("department_specialty").fill_null("").str.to_lowercase()
    return (
        spec.str.contains("family medicine|internal medicine|primary care|general practice|family practice|hospitalist")
        & ~spec.str.contains("cardio")
    )


PATHWAY_SEQ_SLUG: dict[str, str] = {
    "primary_care_followup": "primary_care",
    "stress_or_cardiac_imaging": "stress_test",
    "cardiology_clinic": "cardiology",
    "cardiac_catheterization": "cath",
    "hospital_admission_cardiac_dx": "hospital_cardiac",
    "ed_revisit_chest_pain": "ed_chest_pain",
}

PATHWAY_PRIORITY = pl.DataFrame(
    {
        "pathway_event": [
            "cardiac_catheterization",
            "hospital_admission_cardiac_dx",
            "stress_or_cardiac_imaging",
            "cardiology_clinic",
            "ed_revisit_chest_pain",
            "primary_care_followup",
            "other_or_unclassified",
        ],
        "_prio": [6, 5, 4, 3, 2, 1, 0],
    }
)


def pathway_sequence_from_events(events: list[str | None]) -> str:
    slugs: list[str] = []
    for e in events:
        if not e or e == "other_or_unclassified":
            continue
        slug = PATHWAY_SEQ_SLUG.get(str(e))
        if not slug:
            continue
        if not slugs or slugs[-1] != slug:
            slugs.append(slug)
    return "|".join(slugs[:10])


def terminal_display_name(raw: str | None) -> str:
    if raw is None:
        return "no_follow_up_events"
    if raw == "ed_revisit_chest_pain":
        return "ed_revisit_only"
    if raw == "other_or_unclassified":
        return "other"
    return str(raw)
