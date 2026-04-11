"""Final `cohort_analysis_dataset` column order (Groups A–I)."""

from __future__ import annotations

from .cohort_config import SDOH_DOMAINS

_COLS_ABCD = (
    "patient_key",
    "index_encounter_key",
    "index_date",
    "index_year",
    "index_month",
    "index_dow",
    "days_to_right_censor",
    "index_diagnosis_key",
    "index_diagnosis_value",
    "index_diagnosis_name",
    "index_diagnosis_subcategory",
    "index_is_clearly_cardiac_candidate",
    "index_encounter_type",
    "index_visit_type",
    "index_department_key",
    "index_department_name",
    "index_department_specialty",
    "index_department_type",
    "index_department_census_tract",
    "index_is_ed_visit",
    "index_is_urgent_care",
    "index_is_primary_care",
    "index_is_cardiology",
    "index_is_imaging",
    "index_resulted_in_admission",
    "index_admission_source",
    "index_length_of_stay_hours",
    "index_attending_provider_key",
    "index_attending_specialty",
    "index_attending_type",
    "patient_birth_year_bin",
    "patient_age_bin_at_index",
    "patient_age_group",
    "sex_assigned_at_birth",
    "first_race",
    "omb_race",
    "omb_ethnicity",
    "smoking_status",
    "smoking_status_clean",
    "mychart_status",
    "mychart_activated",
    "is_deceased",
    "census_block_group_fips",
    "census_block_has_location",
    "census_block_population",
    "is_rural_proxy",
    "patient_same_county_as_index_department",
    "patient_census_county_fips_5",
    "patient_census_tract_geoid_11",
    "index_department_census_county_fips_5",
    "patient_home_zcta5",
)

_COLS_E = (
    "n_encounters_prior_180d",
    "n_ed_visits_prior_180d",
    "n_cardiology_visits_prior_180d",
    "had_prior_cardiac_dx",
    "had_prior_chest_pain",
    "had_prior_hypertension_dx",
    "had_prior_diabetes_dx",
    "had_prior_copd_dx",
    "had_prior_anxiety_dx",
)

_COLS_F = (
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
)

_COLS_G = (
    "outcome_received_cardiac_workup",
    "outcome_primary_cardiac_dx_90d",
    "outcome_mi_90d",
    "outcome_any_cardiac_dx_90d",
    "outcome_death_within_year_of_index",
)

_COLS_H = tuple(f"sdoh_{d}_asked" for d in SDOH_DOMAINS) + tuple(f"sdoh_{d}_positive" for d in SDOH_DOMAINS) + (
    "sdoh_any_screened",
    "sdoh_any_positive",
)

_COLS_I = (
    "flag_missing_sex",
    "flag_missing_census",
    "flag_missing_department",
    "flag_right_censored_lite",
)

COHORT_DATASET_COLUMN_ORDER: tuple[str, ...] = _COLS_ABCD + _COLS_E + _COLS_F + _COLS_G + _COLS_H + _COLS_I
