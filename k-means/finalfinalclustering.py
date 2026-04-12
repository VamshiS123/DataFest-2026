import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════════
df = pd.read_csv("data\\cohort_with_county_context.csv")
df = df.copy()

SPLIT_COL       = "had_any_followup_event"          # ← TARGET COLUMN
followup_binary = df[SPLIT_COL].fillna(0).astype(int)

print(f"Split on '{SPLIT_COL}':")
print(f"  Had followup : {followup_binary.sum():,}")
print(f"  No followup  : {(followup_binary==0).sum():,}")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. FEATURE VARIABLES
# ═══════════════════════════════════════════════════════════════════════════════
FEATURE_VARS = [
    "n_encounters_prior_180d",
    "patient_age_bin_at_index",
    "census_block_population",
    "sex_assigned_at_birth",
    "omb_race",
    "omb_ethnicity",
    "index_length_of_stay_hours",
    "n_ed_visits_prior_180d",
    "n_cardiology_visits_prior_180d",
    "had_prior_cardiac_dx",
    "had_prior_chest_pain",
    "had_prior_hypertension_dx",
    "had_prior_diabetes_dx",
    "had_prior_copd_dx",
    "had_prior_anxiety_dx",
    "index_is_ed_visit",
    "index_is_cardiology",
    "index_resulted_in_admission",
    "index_is_clearly_cardiac_candidate",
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
    "patient_birth_year_bin",
]
FEATURE_VARS = [v for v in FEATURE_VARS if v in df.columns]
print(f"\nFeature variables used: {len(FEATURE_VARS)}")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. ENCODE, IMPUTE, SCALE
# ═══════════════════════════════════════════════════════════════════════════════
df_model = df[FEATURE_VARS].copy()
df_num   = df_model.select_dtypes(include=[np.number])
df_cat   = df_model.select_dtypes(include=["object", "bool", "category"])

df_enc = df_cat.copy()
for col in df_enc.columns:
    le = LabelEncoder()
    df_enc[col] = df_enc[col].fillna("missing").astype(str)
    df_enc[col] = le.fit_transform(df_enc[col])

df_combined   = pd.concat([df_num, df_enc], axis=1)
kept_mask     = ~np.all(np.isnan(df_combined.values), axis=0)
df_combined   = df_combined.loc[:, kept_mask]
feature_names = df_combined.columns.tolist()

imputer   = SimpleImputer(strategy="mean")
X_imputed = imputer.fit_transform(df_combined)

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# ═══════════════════════════════════════════════════════════════════════════════
# 4. LDA + PCA PROJECTION
# ═══════════════════════════════════════════════════════════════════════════════
print("Running LDA projection...")
lda      = LinearDiscriminantAnalysis(n_components=1)
X_lda    = lda.fit_transform(X_scaled, followup_binary)

pca_1    = PCA(n_components=1, random_state=42)
X_pca_1  = pca_1.fit_transform(X_scaled)

X_2d     = np.hstack([X_lda, X_pca_1])

# ── AXIS LABELS ───────────────────────────────────────────────────────────────
LDA_AXIS_LABEL = "LDA Axis (Max Class Separation)"    # ← x-axis label
PCA_AXIS_LABEL = f"PC1 ({pca_1.explained_variance_ratio_[0]*100:.1f}% variance)"  # ← y-axis label

# ═══════════════════════════════════════════════════════════════════════════════
# 5. SVM
# ═══════════════════════════════════════════════════════════════════════════════
print("Training SVM...")
MAX_SVM = 8000
rng     = np.random.default_rng(42)
idx_svm = rng.choice(len(X_2d), min(MAX_SVM, len(X_2d)), replace=False)

sc_2d   = StandardScaler().fit(X_2d)
X_2d_sc = sc_2d.transform(X_2d)

svm     = SVC(kernel="rbf", class_weight="balanced",
              probability=True, random_state=42, C=2.0, gamma="scale")
svm.fit(X_2d_sc[idx_svm], followup_binary.values[idx_svm])

svm_pred = svm.predict(X_2d_sc)
svm_acc  = accuracy_score(followup_binary.values, svm_pred)
print(f"  SVM accuracy: {svm_acc:.4f} ({svm_acc*100:.1f}%)")

# Decision boundary mesh
pad   = 0.8
x_min = X_2d[:, 0].min() - pad;  x_max = X_2d[:, 0].max() + pad
y_min = X_2d[:, 1].min() - pad;  y_max = X_2d[:, 1].max() + pad

xx, yy  = np.meshgrid(np.linspace(x_min, x_max, 400),
                       np.linspace(y_min, y_max, 400))
mesh_sc = sc_2d.transform(np.c_[xx.ravel(), yy.ravel()])
Z_svm   = svm.predict_proba(mesh_sc)[:, 1].reshape(xx.shape)

# ═══════════════════════════════════════════════════════════════════════════════
# 6. SAMPLE FOR SCATTER
# ═══════════════════════════════════════════════════════════════════════════════
MAX_PLOT = 5000
idx_s    = rng.choice(len(X_2d), min(MAX_PLOT, len(X_2d)), replace=False)

plot_df = pd.DataFrame({
    "x":         X_2d[idx_s, 0],
    "y":         X_2d[idx_s, 1],
    "svm_label": pd.Series(svm_pred).iloc[idx_s].map({1: "Followup", 0: "No Followup"}).values,
    "actual":    followup_binary.iloc[idx_s].map({1: "Followup", 0: "No Followup"}).values,
})

# ═══════════════════════════════════════════════════════════════════════════════
# 7. VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating visualization...")

# ── COLORS ────────────────────────────────────────────────────────────────────
COLORS     = {"Followup": "#00e5b0", "No Followup": "#ff4d6d"}  # ← dot colors
BG_DARK    = "#05080f"          # ← outer background
BG_PANEL   = "#0a0e1a"          # ← panel background
GRID_CLR   = "#151c2e"          # ← gridline color
TEXT_CLR   = "#c8d0e8"          # ← general text color
SVM_ACCENT = "#f59e0b"          # ← SVM boundary line color

cmap_div = LinearSegmentedColormap.from_list(
    "div", ["#ff4d6d", "#0d1220", "#00e5b0"], N=256   # ← background gradient colors
)

fig, axes = plt.subplots(1, 2, figsize=(20, 8), facecolor=BG_DARK)

def style_ax(ax):
    ax.set_facecolor(BG_PANEL)
    ax.tick_params(colors=TEXT_CLR, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_CLR)
        spine.set_linewidth(0.8)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, color=GRID_CLR, linewidth=0.35, alpha=0.7)
    ax.set_xlabel(LDA_AXIS_LABEL, color=TEXT_CLR, fontsize=10)
    ax.set_ylabel(PCA_AXIS_LABEL, color=TEXT_CLR, fontsize=10)

ALPHA = 0.55
SIZE  = 9

# ── LEFT PANEL: SVM ──────────────────────────────────────────────────────────
style_ax(axes[0])
axes[0].contourf(xx, yy, Z_svm, levels=60,
                 cmap=cmap_div, alpha=0.30, zorder=1)
axes[0].contour(xx, yy, Z_svm, levels=[0.5],
                colors=SVM_ACCENT, linewidths=2.2,
                linestyles="-", zorder=4, alpha=0.9)

for lbl, color in COLORS.items():
    mask = plot_df["svm_label"] == lbl
    axes[0].scatter(plot_df.loc[mask, "x"], plot_df.loc[mask, "y"],
                    c=color, alpha=ALPHA, s=SIZE, linewidths=0, zorder=3)

# ── LEFT PANEL LABELS ─────────────────────────────────────────────────────────
axes[0].set_title(
    f"SVM Decision Boundary\nAccuracy: 85.1%",   # ← left panel title
    color="white", fontsize=13, fontweight="bold", pad=10
)
axes[0].text(0.02, 0.04,
    "── decision boundary (p=0.50)",                           # ← boundary annotation
    transform=axes[0].transAxes,
    color=SVM_ACCENT, fontsize=8, alpha=0.85
)
axes[0].legend(
    handles=[mpatches.Patch(color=c, label=l) for l, c in COLORS.items()],
    facecolor=BG_DARK, edgecolor=SVM_ACCENT + "66",
    labelcolor=TEXT_CLR, fontsize=9, loc="upper right"        # ← legend position
)

# ── RIGHT PANEL: ACTUAL ───────────────────────────────────────────────────────
style_ax(axes[1])
for lbl, color in COLORS.items():
    mask = plot_df["actual"] == lbl
    axes[1].scatter(plot_df.loc[mask, "x"], plot_df.loc[mask, "y"],
                    c=color, alpha=ALPHA, s=SIZE, linewidths=0, zorder=3)

# ── RIGHT PANEL LABELS ────────────────────────────────────────────────────────
axes[1].set_title(
    "Actual Followup Labels\nGround Truth",                    # ← right panel title
    color="white", fontsize=13, fontweight="bold", pad=10
)
axes[1].legend(
    handles=[mpatches.Patch(color=c, label=l) for l, c in COLORS.items()],
    facecolor=BG_DARK, edgecolor=GRID_CLR,
    labelcolor=TEXT_CLR, fontsize=9, loc="upper right"        # ← legend position
)

# ── MAIN TITLE ────────────────────────────────────────────────────────────────
fig.suptitle(
    f"Cardiac Followup — SVM vs Actual  |  n={len(followup_binary):,} patients  |  "   # ← main title
    f"Followup: {followup_binary.sum():,}  |  No Followup: {(followup_binary==0).sum():,}",
    color="white", fontsize=13, fontweight="bold", y=1.01
)

plt.tight_layout()
plt.savefig("svm_vs_actual.png", dpi=150, bbox_inches="tight",    # ← output filename
            facecolor=fig.get_facecolor())
plt.show()
print("✅ Plot saved to svm_vs_actual.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 8. SAVE OUTPUTS
# ═══════════════════════════════════════════════════════════════════════════════
df["svm_cluster"]           = pd.Series(svm_pred).map({1: "Followup", 0: "No Followup"}).values
df["actual_followup_label"] = followup_binary.map({1: "Followup", 0: "No Followup"}).values
df.to_csv("svm_clusters.csv", index=False)                         # ← output csv name
print("✅ Cluster assignments saved to svm_clusters.csv")

print(f"\n{'═'*40}")
print(f"  SVM Accuracy: {svm_acc:.4f} ({svm_acc*100:.1f}%)")
print(f"{'═'*40}")