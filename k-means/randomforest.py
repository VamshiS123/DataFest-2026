import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

# ── 1. Load data ─────────────────────────────────────────────────────────────
df = pd.read_csv("data\\cohort_with_county_context.csv")
df = df.copy()

TARGET_COL = "n_followup_encounters_90d"

followup_raw    = df[TARGET_COL].copy()
followup_binary = (followup_raw > 0).astype(int)

# ── 2. Define exclusions FIRST ───────────────────────────────────────────────
manual_exclusions = [
    # --- LEAKAGE: post-index outcomes ---
    "n_followup_encounters_90d",
    "n_ed_revisits_90d",
    "had_any_followup_event",
    "pathway_sequence",
    "terminal_state",
    "days_to_right_censor",
    "flag_right_censored_lite",

    # --- IDs & raw dates ---
    "patient_key",
    "index_encounter_key",
    "index_date",
    "index_diagnosis_key",

    # --- Raw geographic IDs ---
    "patient_home_zcta5",
    "patient_census_tract_geoid_11",
    "patient_census_county_fips_5",
    "index_department_census_tract",
    "index_department_census_county_fips_5",
    "census_block_group_fips",
    "census_block_has_location",
    "county_fips",

    # --- Data quality flags ---
    "flag_missing_sex",
    "flag_missing_census",
    "flag_missing_department",

    # --- Raw PLACES scores ---
    "places_access2", "places_arthritis", "places_binge", "places_bphigh",
    "places_bpmed", "places_cancer", "places_casthma", "places_chd",
    "places_checkup", "places_cholscreen", "places_cognition", "places_colon_screen",
    "places_copd", "places_csmoking", "places_dental", "places_depression",
    "places_diabetes", "places_disability", "places_emotionspt", "places_foodinsecu",
    "places_foodstamp", "places_ghlth", "places_hearing", "places_highchol",
    "places_housinsecu", "places_independlive", "places_lacktrpt", "places_loneliness",
    "places_lpa", "places_mammouse", "places_mhlth", "places_mobility",
    "places_obesity", "places_phlth", "places_selfcare", "places_shututility",
    "places_sleep", "places_stroke", "places_teethlost", "places_vision",
    "places_social_need_index", "places_disease_burden_index", "places_has_data",

    # --- Redundant geographic/distance ---
    "distance_to_topeka_km",
    "county_population_2020",

    # --- Newly excluded ---
    "index_diagnosis_name", "index_diagnosis_value", "index_diagnosis_subcategory",
    "omb_ethnicity", "mychart_activated", "distance_tier", "places_chd_burden_tier",
    "n_ed_visits_prior_180d", "had_prior_hypertension_dx", "index_encounter_type",
    "places_uninsured_tier", "places_transport_barrier_tier", "county_population_tier",
    "index_department_type", "index_attending_specialty", "patient_same_county_as_index_department",
    "index_is_imaging", "is_rural_county", "sdoh_any_screened", "index_is_primary_care",
    "had_prior_cardiac_dx", "index_admission_source", "had_prior_diabetes_dx",
    "index_is_cardiology", "in_svh_service_area", "index_attending_type",
    "index_is_clearly_cardiac_candidate", "sdoh_food_insecurity_asked",
    "index_is_urgent_care", "sdoh_transportation_asked", "index_resulted_in_admission",
    "sdoh_financial_strain_asked", "index_is_ed_visit", "had_prior_anxiety_dx",
    "is_deceased", "sdoh_housing_stability_asked", "sdoh_ipv_asked",
    "sdoh_alcohol_use_asked", "had_prior_copd_dx", "sdoh_utilities_asked",
    "sdoh_stress_asked", "sdoh_physical_activity_asked", "sdoh_social_connections_asked",
    "sdoh_any_positive", "sdoh_social_connections_positive", "sdoh_physical_activity_positive",
    "sdoh_depression_asked", "sdoh_food_insecurity_positive", "sdoh_housing_stability_positive",
    "sdoh_financial_strain_positive", "sdoh_transportation_positive", "sdoh_alcohol_use_positive",
    "sdoh_depression_positive", "sdoh_ipv_positive", "had_prior_chest_pain",
    "sdoh_utilities_positive", "sdoh_stress_positive",
    "index_department_specialty", "index_visit_type", "index_year",
    "smoking_status", "mychart_status", "sex_assigned_at_birth",
    "smoking_status_clean", "patient_age_group", "omb_race", "first_race",
    "n_cardiology_visits_prior_180d",
]

# ── 3. Drop target + exclusions ──────────────────────────────────────────────
df_features = df.drop(columns=[TARGET_COL])

all_cols     = df_features.columns.tolist()
leakage_cols = (
    [c for c in all_cols if c.startswith("days_to_first")] +
    [c for c in all_cols if c.startswith("had_") and c.endswith("_90d")] +
    [c for c in all_cols if c.startswith("outcome_")]
)
all_exclusions = list(set(leakage_cols + manual_exclusions))
df_features    = df_features.drop(columns=[c for c in all_exclusions if c in df_features.columns])

# ── 4. Encode categoricals ───────────────────────────────────────────────────
df_numeric     = df_features.select_dtypes(include=[np.number])
df_categorical = df_features.select_dtypes(include=["object", "bool", "category"])

print(f"Numeric columns:     {df_numeric.shape[1]}")
print(f"Categorical columns: {df_categorical.shape[1]}")
print(f"Categorical vars:    {df_categorical.columns.tolist()}")

df_encoded = df_categorical.copy()
for col in df_encoded.columns:
    le = LabelEncoder()
    df_encoded[col] = df_encoded[col].fillna("missing").astype(str)
    df_encoded[col] = le.fit_transform(df_encoded[col])

# ── 5. Combine, impute ───────────────────────────────────────────────────────
df_combined   = pd.concat([df_numeric, df_encoded], axis=1)
feature_names = df_combined.columns.tolist()

kept_mask     = ~np.all(np.isnan(df_combined.values), axis=0)
df_combined   = df_combined.loc[:, kept_mask]
feature_names = df_combined.columns.tolist()

imputer   = SimpleImputer(strategy="mean")
X_imputed = imputer.fit_transform(df_combined)

print(f"\nFinal feature count: {len(feature_names)}")
print(f"Class balance — No Followup: {(followup_binary==0).sum():,} | Followup: {(followup_binary==1).sum():,}")
for f in feature_names:
    print(f"  - {f}")

# ── 6. Train/test split ──────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_imputed, followup_binary,
    test_size=0.2,
    random_state=42,
    stratify=followup_binary
)
print(f"\nTrain size: {len(X_train):,} | Test size: {len(X_test):,}")

# ── 7. Train Random Forest ───────────────────────────────────────────────────
print("\nTraining Random Forest...")
clf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)
clf.fit(X_train, y_train)

# ── 8. Evaluate ──────────────────────────────────────────────────────────────
y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:, 1]
acc    = accuracy_score(y_test, y_pred)

print(f"\n{'═'*55}")
print(f"  Accuracy: {acc:.4f} ({acc*100:.1f}%)")
print(f"{'═'*55}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No Followup", "Followup"]))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(f"                  Predicted No Followup   Predicted Followup")
print(f"  Actual No Followup       {cm[0,0]:>6,}               {cm[0,1]:>6,}")
print(f"  Actual Followup          {cm[1,0]:>6,}               {cm[1,1]:>6,}")

# ── 9. Feature importance ────────────────────────────────────────────────────
importances = pd.Series(clf.feature_importances_, index=feature_names)
top20       = importances.nlargest(20)

print(f"\n{'═'*55}")
print("Top 20 Most Important Variables:")
print(f"{'═'*55}")
print(f"  {'Variable':<40} {'Importance':>10}")
print("  " + "-"*52)
for feat, imp in top20.items():
    print(f"  {feat:<40} {imp:>10.4f}")

# ── 10. Predict on full dataset & save ───────────────────────────────────────
df["predicted_followup"]       = clf.predict(X_imputed)
df["predicted_followup_label"] = df["predicted_followup"].map({0: "No Followup", 1: "Followup"})
df["followup_probability"]     = clf.predict_proba(X_imputed)[:, 1]
df["actual_followup_binary"]   = followup_binary.values
df["actual_followup_count"]    = followup_raw.values

# ── 11. Summary by predicted group ───────────────────────────────────────────
print(f"\n{'═'*55}")
print("Actual Followup Counts by Predicted Group:")
print(f"{'═'*55}")
print(df.groupby("predicted_followup_label")["actual_followup_count"]
      .describe().round(2).to_string())

print("\nPatients with 0 followups per predicted group:")
print(df[df["actual_followup_count"] == 0]
      .groupby("predicted_followup_label").size().to_string())

print("\nPatients with 1+ followups per predicted group:")
print(df[df["actual_followup_count"] > 0]
      .groupby("predicted_followup_label").size().to_string())

# ── 12. Save outputs ─────────────────────────────────────────────────────────
df.to_csv("patient_data_predicted.csv", index=False)

importances_df = importances.reset_index()
importances_df.columns = ["variable", "importance"]
importances_df.sort_values("importance", ascending=False).to_csv("feature_importances.csv", index=False)

print(f"\n✅ Predictions saved to patient_data_predicted.csv")
print(f"✅ Feature importances saved to feature_importances.csv")