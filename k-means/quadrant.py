import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import classification_report

# ── 1. Load data ─────────────────────────────────────────────────────────────
df = pd.read_csv("data\\cohort_with_county_context.csv")
df = df.copy()

TARGET_COL      = "n_followup_encounters_90d"
followup_raw    = df[TARGET_COL].copy()
followup_binary = (followup_raw > 0).astype(int)

# ── 2. Define clinical need score ────────────────────────────────────────────
# Score based on pre-followup clinical severity indicators only
need_vars = [
    "index_is_clearly_cardiac_candidate",
    "index_resulted_in_admission",
    "index_length_of_stay_hours",
    "had_prior_cardiac_dx",
    "had_prior_chest_pain",
    "had_prior_hypertension_dx",
    "index_is_cardiology",
]
need_vars = [v for v in need_vars if v in df.columns]
print(f"Need score variables: {need_vars}")

df_need = df[need_vars].copy()

# Encode any boolean/categorical need vars
for col in df_need.columns:
    if df_need[col].dtype == object or df_need[col].dtype.name == "bool":
        df_need[col] = df_need[col].map({True: 1, False: 0, "Y": 1, "N": 0,
                                          "Yes": 1, "No": 0}).fillna(0)
    elif df_need[col].dtype.name == "category":
        df_need[col] = df_need[col].astype(str).map({"True": 1, "False": 0}).fillna(0)

df_need = df_need.apply(pd.to_numeric, errors="coerce").fillna(0)

# Normalize length of stay to 0-1 scale before summing
los_col = "index_length_of_stay_hours"
if los_col in df_need.columns:
    los_max = df_need[los_col].quantile(0.95)  # cap at 95th percentile
    df_need[los_col] = (df_need[los_col].clip(upper=los_max) / los_max)

# Sum into a single need score, then binarize at median
df["need_score"]    = df_need.sum(axis=1)
need_threshold      = df["need_score"].median()
df["high_need"]     = (df["need_score"] >= need_threshold).astype(int)
df["got_followup"]  = followup_binary.values

print(f"\nNeed score range: {df['need_score'].min():.2f} – {df['need_score'].max():.2f}")
print(f"Need threshold (median): {need_threshold:.2f}")
print(f"High need patients: {df['high_need'].sum():,} | Low need: {(df['high_need']==0).sum():,}")

# ── 3. Assign quadrants ───────────────────────────────────────────────────────
def assign_quadrant(row):
    if row["high_need"] == 1 and row["got_followup"] == 1:
        return "Appropriate Followup"
    elif row["high_need"] == 1 and row["got_followup"] == 0:
        return "Missed — Needed Followup"
    elif row["high_need"] == 0 and row["got_followup"] == 1:
        return "Unnecessary Followup"
    else:
        return "Appropriate No Followup"

df["quadrant"] = df.apply(assign_quadrant, axis=1)

print(f"\n{'═'*55}")
print("Quadrant Distribution:")
print(f"{'═'*55}")
print(df["quadrant"].value_counts().to_string())
print(f"\n{'═'*55}")

# ── 4. Profile features ───────────────────────────────────────────────────────
PROFILE_VARS = [
    "n_encounters_prior_180d",
    "patient_birth_year_bin",
    "index_length_of_stay_hours",
    "census_block_population",
    "index_dow",
    "index_attending_provider_key",
    "index_department_key",
    "index_month",
    "patient_age_bin_at_index",
    "sex_assigned_at_birth",
    "first_race",
    "omb_race",
    "patient_age_group",
    "smoking_status_clean",
    "is_rural_county",
    "distance_tier",
    "county_population_tier",
    "mychart_activated",
    "sdoh_any_positive",
    "sdoh_transportation_positive",
    "sdoh_food_insecurity_positive",
    "sdoh_housing_stability_positive",
    "sdoh_financial_strain_positive",
]
PROFILE_VARS = [v for v in PROFILE_VARS if v in df.columns]
print(f"\nProfiling on {len(PROFILE_VARS)} variables.")

# ── 5. Encode & impute profile features ──────────────────────────────────────
df_profile     = df[PROFILE_VARS].copy()
df_numeric     = df_profile.select_dtypes(include=[np.number])
df_categorical = df_profile.select_dtypes(include=["object", "bool", "category"])

df_encoded = df_categorical.copy()
for col in df_encoded.columns:
    le = LabelEncoder()
    df_encoded[col] = df_encoded[col].fillna("missing").astype(str)
    df_encoded[col] = le.fit_transform(df_encoded[col])

df_combined   = pd.concat([df_numeric, df_encoded], axis=1)
kept_mask     = ~np.all(np.isnan(df_combined.values), axis=0)
df_combined   = df_combined.loc[:, kept_mask]
profile_names = df_combined.columns.tolist()

imputer   = SimpleImputer(strategy="mean")
X_imputed = imputer.fit_transform(df_combined)

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# ── 6. Random Forest per quadrant — feature importance ───────────────────────
QUADRANTS = {
    "Missed — Needed Followup":  "missed",
    "Unnecessary Followup":      "unnecessary",
    "Appropriate Followup":      "appropriate_followup",
    "Appropriate No Followup":   "appropriate_no_followup",
}

FOCUS_PAIR = ("Missed — Needed Followup", "Appropriate Followup")

print(f"\n{'═'*55}")
print("Random Forest Feature Importance per Quadrant:")
print(f"{'═'*55}")

quadrant_importances = {}
for quadrant in QUADRANTS:
    binary_label = (df["quadrant"] == quadrant).astype(int)
    if binary_label.sum() < 50:
        print(f"  Skipping {quadrant} — too few samples ({binary_label.sum()})")
        continue

    clf = RandomForestClassifier(
        n_estimators=100, random_state=42,
        class_weight="balanced", n_jobs=-1
    )
    clf.fit(X_scaled, binary_label)
    importances = pd.Series(clf.feature_importances_, index=profile_names)
    quadrant_importances[quadrant] = importances

    print(f"\n📌 {quadrant} (n={binary_label.sum():,})")
    print(f"  {'Variable':<35} {'Importance':>10}")
    print("  " + "-"*47)
    for feat, imp in importances.nlargest(10).items():
        print(f"  {feat:<35} {imp:>10.4f}")

# ── 7. Key comparison: Missed vs Appropriate Followup ────────────────────────
print(f"\n{'═'*55}")
print("Key Comparison: Missed vs Appropriate Followup")
print(f"{'═'*55}")

missed_mask      = df["quadrant"] == "Missed — Needed Followup"
appropriate_mask = df["quadrant"] == "Appropriate Followup"
combined_mask    = missed_mask | appropriate_mask

X_focus = X_scaled[combined_mask]
y_focus = missed_mask[combined_mask].astype(int).values

clf_focus = RandomForestClassifier(
    n_estimators=200, random_state=42,
    class_weight="balanced", n_jobs=-1
)
clf_focus.fit(X_focus, y_focus)
focus_importances = pd.Series(clf_focus.feature_importances_, index=profile_names)

print(f"\nTop 15 variables distinguishing Missed from Appropriate Followup:")
print(f"  {'Variable':<35} {'Importance':>10}")
print("  " + "-"*47)
for feat, imp in focus_importances.nlargest(15).items():
    print(f"  {feat:<35} {imp:>10.4f}")

# ── 8. Demographic breakdown per quadrant ────────────────────────────────────
print(f"\n{'═'*55}")
print("Demographic Breakdown by Quadrant:")
print(f"{'═'*55}")

demo_vars = [v for v in ["first_race", "sex_assigned_at_birth",
                          "patient_age_group", "is_rural_county"] if v in df.columns]
for var in demo_vars:
    print(f"\n{var}:")
    breakdown = df.groupby(["quadrant", var]).size().unstack(fill_value=0)
    breakdown_pct = breakdown.div(breakdown.sum(axis=1), axis=0).round(3) * 100
    print(breakdown_pct.to_string())

# ── 9. PCA visualization ──────────────────────────────────────────────────────
print("\nGenerating quadrant visualization...")
pca           = PCA(n_components=2, random_state=42)
X_pca         = pca.fit_transform(X_scaled)
var_explained = pca.explained_variance_ratio_

MAX_PLOT_POINTS = 5000
idx_sample = np.random.choice(len(X_pca), min(MAX_PLOT_POINTS, len(X_pca)), replace=False)

QUAD_COLORS = {
    "Appropriate Followup":      "#00c9a7",
    "Missed — Needed Followup":  "#ff4757",
    "Unnecessary Followup":      "#ffa502",
    "Appropriate No Followup":   "#747d8c",
}

plot_df = pd.DataFrame({
    "PC1":      X_pca[idx_sample, 0],
    "PC2":      X_pca[idx_sample, 1],
    "quadrant": df["quadrant"].iloc[idx_sample].values,
})

fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.patch.set_facecolor("#0f1117")

for ax in axes:
    ax.set_facecolor("#1a1d27")
    ax.tick_params(colors="#aaaaaa", labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333344")

# ── Left: all 4 quadrants ─────────────────────────────────────────────────────
for quad, color in QUAD_COLORS.items():
    mask = plot_df["quadrant"] == quad
    axes[0].scatter(
        plot_df.loc[mask, "PC1"], plot_df.loc[mask, "PC2"],
        c=color, alpha=0.4, s=8, linewidths=0, label=f"{quad} (n={mask.sum():,})"
    )

axes[0].set_title("All 4 Patient Quadrants", color="white", fontsize=13,
                  pad=12, fontweight="bold")
axes[0].set_xlabel(f"PC1 ({var_explained[0]*100:.1f}% variance)", color="#aaaaaa", fontsize=10)
axes[0].set_ylabel(f"PC2 ({var_explained[1]*100:.1f}% variance)", color="#aaaaaa", fontsize=10)
axes[0].legend(handles=[mpatches.Patch(color=c, label=l) for l, c in QUAD_COLORS.items()],
               facecolor="#1a1d27", edgecolor="#333344", labelcolor="white",
               fontsize=8, loc="upper right")

# ── Right: focus — missed vs appropriate followup ─────────────────────────────
FOCUS_COLORS = {
    "Missed — Needed Followup": "#ff4757",
    "Appropriate Followup":     "#00c9a7",
}
focus_mask = plot_df["quadrant"].isin(FOCUS_COLORS.keys())
for quad, color in FOCUS_COLORS.items():
    mask = plot_df["quadrant"] == quad
    axes[1].scatter(
        plot_df.loc[mask, "PC1"], plot_df.loc[mask, "PC2"],
        c=color, alpha=0.5, s=8, linewidths=0,
        label=f"{quad} (n={mask.sum():,})"
    )

axes[1].set_title("Key Comparison: Missed vs Appropriate Followup",
                  color="white", fontsize=13, pad=12, fontweight="bold")
axes[1].set_xlabel(f"PC1 ({var_explained[0]*100:.1f}% variance)", color="#aaaaaa", fontsize=10)
axes[1].set_ylabel(f"PC2 ({var_explained[1]*100:.1f}% variance)", color="#aaaaaa", fontsize=10)
axes[1].legend(handles=[mpatches.Patch(color=c, label=l) for l, c in FOCUS_COLORS.items()],
               facecolor="#1a1d27", edgecolor="#333344", labelcolor="white",
               fontsize=8, loc="upper right")

fig.suptitle(
    "Patient Followup Quadrant Analysis\n"
    f"PCA Projection ({var_explained[0]*100:.1f}% + {var_explained[1]*100:.1f}% variance explained)",
    color="white", fontsize=14, fontweight="bold", y=1.02
)

plt.tight_layout()
plt.savefig("quadrant_clusters.png", dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.show()
print("✅ Quadrant plot saved to quadrant_clusters.png")

# ── 10. Save outputs ──────────────────────────────────────────────────────────
df["actual_followup_count"] = followup_raw.values
df.to_csv("quadrant_patient_profiles.csv", index=False)

focus_imp_df = focus_importances.reset_index()
focus_imp_df.columns = ["variable", "importance"]
focus_imp_df.sort_values("importance", ascending=False).to_csv(
    "quadrant_missed_vs_appropriate_importances.csv", index=False
)

print("✅ Patient profiles saved to quadrant_patient_profiles.csv")
print("✅ Feature importances saved to quadrant_missed_vs_appropriate_importances.csv")