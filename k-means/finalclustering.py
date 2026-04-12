import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import ttest_ind, mannwhitneyu, chi2_contingency
import warnings
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
# 1. LOAD & SPLIT BY had_any_followup_event
# ═══════════════════════════════════════════════════════════════════════════════
df = pd.read_csv("data\\cohort_with_county_context.csv")
df = df.copy()

SPLIT_COL = "had_any_followup_event"
if SPLIT_COL not in df.columns:
    raise ValueError(f"Column '{SPLIT_COL}' not found in dataset.")

# Binary label: 1 = had followup, 0 = no followup
followup_binary = df[SPLIT_COL].fillna(0).astype(int)
print(f"Split on '{SPLIT_COL}':")
print(f"  Had followup    : {followup_binary.sum():,}")
print(f"  No followup     : {(followup_binary==0).sum():,}")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. FEATURE VARIABLES  (no leakage — pre-index only)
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
df_model   = df[FEATURE_VARS].copy()
df_num     = df_model.select_dtypes(include=[np.number])
df_cat     = df_model.select_dtypes(include=["object", "bool", "category"])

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

scaler    = StandardScaler()
X_scaled  = scaler.fit_transform(X_imputed)

# ═══════════════════════════════════════════════════════════════════════════════
# 4. FIND MOST SEPARATING VARIABLES  (statistical tests)
# ═══════════════════════════════════════════════════════════════════════════════
print("\nFinding most significant variables between groups...")

group0 = X_imputed[followup_binary == 0]  # no followup
group1 = X_imputed[followup_binary == 1]  # had followup

separation_scores = []
for i, feat in enumerate(feature_names):
    col0 = group0[:, i]
    col1 = group1[:, i]
    try:
        stat, pval = mannwhitneyu(col0, col1, alternative="two-sided")
        effect     = abs(col1.mean() - col0.mean()) / (X_imputed[:, i].std() + 1e-9)
        separation_scores.append({"feature": feat, "p_value": pval, "effect_size": effect})
    except Exception:
        pass

sep_df = pd.DataFrame(separation_scores).sort_values("effect_size", ascending=False)
sep_df.to_csv("followup_separation_stats.csv", index=False)

print(f"\nTop 15 variables most separating the two groups:")
print(f"  {'Variable':<40} {'Effect Size':>12} {'p-value':>12}")
print("  " + "-"*66)
for _, row in sep_df.head(15).iterrows():
    sig = "***" if row["p_value"] < 0.001 else ("**" if row["p_value"] < 0.01 else "*")
    print(f"  {row['feature']:<40} {row['effect_size']:>12.4f} {row['p_value']:>11.4e} {sig}")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. PROJECT WITH LDA FOR MAXIMUM SEPARATION  (supervised projection)
#    LDA finds the axis of maximum class separation — far better than PCA
#    for distinct visual clusters.
# ═══════════════════════════════════════════════════════════════════════════════
print("\nRunning LDA for maximum-separation projection...")
lda        = LinearDiscriminantAnalysis(n_components=1)
X_lda      = lda.fit_transform(X_scaled, followup_binary)  # 1D LDA axis

# Combine LDA axis with top PCA component for 2D plot
pca_1      = PCA(n_components=1, random_state=42)
X_pca_1    = pca_1.fit_transform(X_scaled)

# 2D space: LDA (max separation) on x-axis, PCA1 (max variance) on y-axis
X_2d       = np.hstack([X_lda, X_pca_1])
lda_var    = "LDA Axis (Max Class Separation)"
pca_var    = f"PC1 ({pca_1.explained_variance_ratio_[0]*100:.1f}% variance)"

# Also compute standard 2D PCA for comparison
pca_2         = PCA(n_components=2, random_state=42)
X_pca_2       = pca_2.fit_transform(X_scaled)
var_explained = pca_2.explained_variance_ratio_

print(f"LDA projection complete — separation maximized on x-axis")

# ═══════════════════════════════════════════════════════════════════════════════
# 6. K-MEANS
# ═══════════════════════════════════════════════════════════════════════════════
print("Running K-Means...")
kmeans     = KMeans(n_clusters=2, random_state=42, n_init=20)
km_labels  = kmeans.fit_predict(X_scaled)

temp_km    = pd.DataFrame({"cluster": km_labels, "followup": followup_binary.values})
rate_km    = temp_km.groupby("cluster")["followup"].mean()
yes_km     = int(rate_km.idxmax())
no_km      = int(rate_km.idxmin())
km_map     = {yes_km: "Followup", no_km: "No Followup"}
km_acc     = accuracy_score(followup_binary.values,
                             pd.Series(km_labels).map({yes_km: 1, no_km: 0}).values)
print(f"  K-Means accuracy: {km_acc:.4f} ({km_acc*100:.1f}%)")

# ═══════════════════════════════════════════════════════════════════════════════
# 7. GMM
# ═══════════════════════════════════════════════════════════════════════════════
print("Running GMM...")
n_pca      = min(5, len(feature_names))
pca_5      = PCA(n_components=n_pca, random_state=42)
X_pca_5    = StandardScaler().fit_transform(pca_5.fit_transform(X_scaled))

gmm        = GaussianMixture(n_components=2, covariance_type="full",
                              random_state=42, n_init=20)
gmm_labels = gmm.fit_predict(X_pca_5)

temp_gmm   = pd.DataFrame({"cluster": gmm_labels, "followup": followup_binary.values})
rate_gmm   = temp_gmm.groupby("cluster")["followup"].mean()
yes_gmm    = int(rate_gmm.idxmax())
no_gmm     = int(rate_gmm.idxmin())
gmm_map    = {yes_gmm: "Followup", no_gmm: "No Followup"}
gmm_acc    = accuracy_score(followup_binary.values,
                             pd.Series(gmm_labels).map({yes_gmm: 1, no_gmm: 0}).values)
print(f"  GMM accuracy: {gmm_acc:.4f} ({gmm_acc*100:.1f}%)")

# ═══════════════════════════════════════════════════════════════════════════════
# 8. SVM  (trained on LDA+PCA 2D space for visualization)
# ═══════════════════════════════════════════════════════════════════════════════
print("Training SVM (on LDA+PCA 2D space)...")
MAX_SVM    = 8000
rng        = np.random.default_rng(42)
idx_svm    = rng.choice(len(X_2d), min(MAX_SVM, len(X_2d)), replace=False)

sc_2d      = StandardScaler().fit(X_2d)
X_2d_sc    = sc_2d.transform(X_2d)

svm        = SVC(kernel="rbf", class_weight="balanced",
                 probability=True, random_state=42, C=2.0, gamma="scale")
svm.fit(X_2d_sc[idx_svm], followup_binary.values[idx_svm])

svm_pred   = svm.predict(X_2d_sc)
svm_acc    = accuracy_score(followup_binary.values, svm_pred)
print(f"  SVM accuracy: {svm_acc:.4f} ({svm_acc*100:.1f}%)")

# SVM decision boundary mesh
pad        = 0.8
x_min = X_2d[:, 0].min() - pad;  x_max = X_2d[:, 0].max() + pad
y_min = X_2d[:, 1].min() - pad;  y_max = X_2d[:, 1].max() + pad

xx, yy     = np.meshgrid(np.linspace(x_min, x_max, 400),
                          np.linspace(y_min, y_max, 400))
mesh_sc    = sc_2d.transform(np.c_[xx.ravel(), yy.ravel()])
Z_svm      = svm.predict_proba(mesh_sc)[:, 1].reshape(xx.shape)

# GMM viz boundary in LDA+PCA space
sc_viz     = StandardScaler().fit(X_2d)
X_2d_viz   = sc_viz.transform(X_2d)
gmm_viz    = GaussianMixture(n_components=2, covariance_type="full",
                              random_state=42, n_init=20)
gmm_viz.fit(X_2d_viz)
labels_viz = gmm_viz.predict(X_2d_viz)
temp_v     = pd.DataFrame({"c": labels_viz, "f": followup_binary.values})
yes_v      = int(temp_v.groupby("c")["f"].mean().idxmax())
mesh_viz   = sc_viz.transform(np.c_[xx.ravel(), yy.ravel()])
Z_gmm      = gmm_viz.predict_proba(mesh_viz)[:, yes_v].reshape(xx.shape)

# KMeans boundary mesh (predict cluster for each mesh point)
km_mesh_labels  = kmeans.predict(
    scaler.inverse_transform(
        np.hstack([
            # approximate inverse: reconstruct scaled features from LDA+PCA is not direct
            # instead retrain a lightweight KMeans boundary via SVC proxy
            np.zeros((xx.ravel().shape[0], X_scaled.shape[1]))
        ])
    )
)
# Better approach: train a fast SVC proxy on LDA+PCA to mimic KMeans boundary
km_proxy = SVC(kernel="rbf", probability=True, random_state=42, C=1.0, gamma="scale")
km_proxy.fit(X_2d_sc[idx_svm],
             pd.Series(km_labels).iloc[idx_svm].map({yes_km: 1, no_km: 0}).values)
Z_km = km_proxy.predict_proba(mesh_sc)[:, 1].reshape(xx.shape)

print("All models complete.")

# ═══════════════════════════════════════════════════════════════════════════════
# 9. SAMPLE FOR SCATTER PLOTS
# ═══════════════════════════════════════════════════════════════════════════════
MAX_PLOT   = 5000
idx_s      = rng.choice(len(X_2d), min(MAX_PLOT, len(X_2d)), replace=False)

plot_df    = pd.DataFrame({
    "x":         X_2d[idx_s, 0],
    "y":         X_2d[idx_s, 1],
    "km_label":  pd.Series(km_labels).iloc[idx_s].map(km_map).values,
    "gmm_label": pd.Series(gmm_labels).iloc[idx_s].map(gmm_map).values,
    "svm_label": pd.Series(svm_pred).iloc[idx_s].map({1: "Followup", 0: "No Followup"}).values,
    "actual":    followup_binary.iloc[idx_s].map({1: "Followup", 0: "No Followup"}).values,
})

# ═══════════════════════════════════════════════════════════════════════════════
# 10. VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating visualization...")

COLORS    = {"Followup": "#00e5b0", "No Followup": "#ff4d6d"}
BG_DARK   = "#05080f"
BG_PANEL  = "#0a0e1a"
GRID_CLR  = "#151c2e"
TEXT_CLR  = "#c8d0e8"
ACCENT    = "#4fc3f7"

cmap_div  = LinearSegmentedColormap.from_list(
    "div", ["#ff4d6d", "#0d1220", "#00e5b0"], N=256
)

fig = plt.figure(figsize=(28, 22), facecolor=BG_DARK)
gs_outer = gridspec.GridSpec(3, 1, figure=fig,
                              hspace=0.52, top=0.94, bottom=0.04,
                              left=0.04, right=0.97)

# ─── Row 0: Title stats bar ───────────────────────────────────────────────────
ax_stats = fig.add_subplot(gs_outer[0])
ax_stats.set_facecolor(BG_PANEL)
for spine in ax_stats.spines.values():
    spine.set_edgecolor(GRID_CLR)

models = [
    ("K-Means",  km_acc,  "#4fc3f7"),
    ("GMM",      gmm_acc, "#a78bfa"),
    ("SVM",      svm_acc, "#f59e0b"),
]
bar_x = [0.18, 0.50, 0.82]
for (name, acc_val, color), bx in zip(models, bar_x):
    ax_stats.add_patch(plt.Rectangle((bx - 0.14, 0.08), 0.28, 0.78,
                                      facecolor=color + "18",
                                      edgecolor=color + "66",
                                      linewidth=1.2,
                                      transform=ax_stats.transAxes,
                                      clip_on=False))
    ax_stats.text(bx, 0.68, f"{acc_val*100:.1f}%",
                  transform=ax_stats.transAxes,
                  color=color, fontsize=28, fontweight="bold",
                  ha="center", va="center")
    ax_stats.text(bx, 0.28, name,
                  transform=ax_stats.transAxes,
                  color=TEXT_CLR, fontsize=13, ha="center", va="center",
                  fontweight="bold")

ax_stats.text(0.5, 1.08,
              f"Cardiac Followup Clustering — Split on '{SPLIT_COL}'",
              transform=ax_stats.transAxes,
              color="white", fontsize=17, fontweight="bold",
              ha="center", va="bottom")
ax_stats.text(0.5, -0.18,
              f"Projection: LDA (max class separation) × PC1  |  "
              f"n={len(followup_binary):,} patients  |  "
              f"Followup: {followup_binary.sum():,}  |  "
              f"No Followup: {(followup_binary==0).sum():,}",
              transform=ax_stats.transAxes,
              color=TEXT_CLR, fontsize=9, ha="center", va="top", alpha=0.8)

ax_stats.set_xlim(0, 1); ax_stats.set_ylim(0, 1)
ax_stats.axis("off")

# ─── Row 1: 4 cluster panels ─────────────────────────────────────────────────
gs_plots = gridspec.GridSpecFromSubplotSpec(
    1, 4, subplot_spec=gs_outer[1], wspace=0.06
)
axes_plots = [fig.add_subplot(gs_plots[i]) for i in range(4)]

ALPHA = 0.55
SIZE  = 9

def style_ax(ax):
    ax.set_facecolor(BG_PANEL)
    ax.tick_params(colors=TEXT_CLR, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_CLR); spine.set_linewidth(0.8)
    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
    ax.grid(True, color=GRID_CLR, linewidth=0.35, alpha=0.7)
    ax.set_xlabel(lda_var, color=TEXT_CLR, fontsize=8)
    ax.set_ylabel(pca_var, color=TEXT_CLR, fontsize=8)

panel_configs = [
    ("K-Means Clustering",   f"Accuracy: {km_acc*100:.1f}%",  "km_label",  Z_km,  "#4fc3f7"),
    ("GMM Clustering",       f"Accuracy: {gmm_acc*100:.1f}%", "gmm_label", Z_gmm, "#a78bfa"),
    ("SVM Decision Boundary",f"Accuracy: {svm_acc*100:.1f}%", "svm_label", Z_svm, "#f59e0b"),
    ("Actual Labels",        "Ground Truth",                   "actual",    None,  "#ffffff"),
]

for ax, (title, subtitle, label_col, Z_boundary, accent_col) in \
        zip(axes_plots, panel_configs):
    style_ax(ax)

    # Decision boundary fill
    if Z_boundary is not None:
        ax.contourf(xx, yy, Z_boundary, levels=60,
                    cmap=cmap_div, alpha=0.30, zorder=1)
        ax.contour(xx, yy, Z_boundary, levels=[0.5],
                   colors=accent_col, linewidths=2.2,
                   linestyles="-", zorder=4, alpha=0.9)

    # Scatter points
    for lbl, color in COLORS.items():
        mask = plot_df[label_col] == lbl
        ax.scatter(plot_df.loc[mask, "x"], plot_df.loc[mask, "y"],
                   c=color, alpha=ALPHA, s=SIZE, linewidths=0,
                   zorder=3, label=lbl)

    # K-Means centroids projected into LDA+PCA space
    if label_col == "km_label":
        cents_sc  = scaler.transform(
                        imputer.transform(df_combined)
                    ) if False else kmeans.cluster_centers_
        # Project centroids through LDA and PCA
        cents_lda = lda.transform(cents_sc)
        cents_pca = pca_1.transform(cents_sc)
        cents_2d  = np.hstack([cents_lda, cents_pca])
        for cid in range(2):
            lbl   = km_map[cid]; color = COLORS[lbl]
            ax.scatter(cents_2d[cid, 0], cents_2d[cid, 1],
                       c=color, s=280, marker="X",
                       edgecolors="white", linewidths=2.0, zorder=7)

    ax.set_title(f"{title}\n{subtitle}",
                 color="white", fontsize=11, fontweight="bold", pad=8)
    ax.legend(handles=[mpatches.Patch(color=c, label=l)
                        for l, c in COLORS.items()],
              facecolor=BG_DARK, edgecolor=accent_col + "66",
              labelcolor=TEXT_CLR, fontsize=8,
              loc="upper right", framealpha=0.9)

    # Boundary label
    if Z_boundary is not None:
        ax.text(0.02, 0.04, f"── decision boundary (p=0.50)",
                transform=ax.transAxes, color=accent_col,
                fontsize=7, alpha=0.85)

# ─── Row 2: Top separating variables (horizontal bar chart) ──────────────────
gs_bar = gridspec.GridSpecFromSubplotSpec(
    1, 2, subplot_spec=gs_outer[2], wspace=0.25
)

# Left: effect size bar chart
ax_bar = fig.add_subplot(gs_bar[0])
ax_bar.set_facecolor(BG_PANEL)
ax_bar.tick_params(colors=TEXT_CLR, labelsize=9)
for spine in ax_bar.spines.values():
    spine.set_edgecolor(GRID_CLR); spine.set_linewidth(0.8)
ax_bar.grid(axis="x", color=GRID_CLR, linewidth=0.5, alpha=0.8)

top_n    = 15
top_vars = sep_df.head(top_n)
y_pos    = np.arange(top_n)

bar_colors = [
    LinearSegmentedColormap.from_list("c", ["#4fc3f7", "#00e5b0"], N=top_n)(i / top_n)
    for i in range(top_n)
]

bars = ax_bar.barh(y_pos, top_vars["effect_size"].values[::-1],
                   color=bar_colors[::-1], alpha=0.88, height=0.65,
                   edgecolor="none")

ax_bar.set_yticks(y_pos)
ax_bar.set_yticklabels(top_vars["feature"].values[::-1],
                        color=TEXT_CLR, fontsize=8.5)
ax_bar.set_xlabel("Effect Size (Cohen's d equivalent)", color=TEXT_CLR, fontsize=9)
ax_bar.set_title(f"Top {top_n} Variables Driving Followup Separation",
                 color="white", fontsize=12, fontweight="bold", pad=8)

for bar_rect, (_, row) in zip(bars, top_vars.iloc[::-1].iterrows()):
    sig = "***" if row["p_value"] < 0.001 else ("**" if row["p_value"] < 0.01 else "*")
    ax_bar.text(bar_rect.get_width() + 0.002, bar_rect.get_y() + bar_rect.get_height()/2,
                sig, va="center", color="#fbbf24", fontsize=9, fontweight="bold")

ax_bar.set_facecolor(BG_PANEL)

# Right: group mean comparison for top 8 variables
ax_means = fig.add_subplot(gs_bar[1])
ax_means.set_facecolor(BG_PANEL)
ax_means.tick_params(colors=TEXT_CLR, labelsize=9)
for spine in ax_means.spines.values():
    spine.set_edgecolor(GRID_CLR); spine.set_linewidth(0.8)
ax_means.grid(axis="x", color=GRID_CLR, linewidth=0.5, alpha=0.8)

top8      = sep_df.head(8)["feature"].values
feat_idx  = [feature_names.index(f) for f in top8 if f in feature_names]
top8      = [feature_names[i] for i in feat_idx]

means0    = group0[:, feat_idx].mean(axis=0)
means1    = group1[:, feat_idx].mean(axis=0)

# Normalize to z-scores for fair comparison
global_m  = X_imputed[:, feat_idx].mean(axis=0)
global_s  = X_imputed[:, feat_idx].std(axis=0) + 1e-9
z0        = (means0 - global_m) / global_s
z1        = (means1 - global_m) / global_s

n_vars    = len(top8)
y_pos2    = np.arange(n_vars)
bar_h     = 0.35

ax_means.barh(y_pos2 + bar_h/2, z1, height=bar_h,
              color="#00e5b0", alpha=0.85, label="Had Followup", edgecolor="none")
ax_means.barh(y_pos2 - bar_h/2, z0, height=bar_h,
              color="#ff4d6d", alpha=0.85, label="No Followup", edgecolor="none")
ax_means.axvline(0, color=TEXT_CLR, linewidth=0.8, alpha=0.5)

ax_means.set_yticks(y_pos2)
ax_means.set_yticklabels(top8, color=TEXT_CLR, fontsize=8.5)
ax_means.set_xlabel("Z-Score vs Global Mean", color=TEXT_CLR, fontsize=9)
ax_means.set_title("Group Mean Comparison\n(Top 8 Separating Variables)",
                   color="white", fontsize=12, fontweight="bold", pad=8)
ax_means.legend(facecolor=BG_DARK, edgecolor=GRID_CLR,
                labelcolor=TEXT_CLR, fontsize=9, loc="lower right")

plt.savefig("followup_split_clustering.png", dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.show()
print("✅ Plot saved to followup_split_clustering.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 11. SAVE OUTPUTS
# ═══════════════════════════════════════════════════════════════════════════════
df["km_cluster"]    = pd.Series(km_labels).map(km_map).values
df["gmm_cluster"]   = pd.Series(gmm_labels).map(gmm_map).values
df["svm_cluster"]   = pd.Series(svm_pred).map({1: "Followup", 0: "No Followup"}).values
df["actual_followup_label"] = followup_binary.map({1: "Followup", 0: "No Followup"}).values

df.to_csv("followup_split_clusters.csv", index=False)
print("✅ Cluster assignments saved to followup_split_clusters.csv")
print("✅ Separation stats saved to followup_separation_stats.csv")

print(f"\n{'═'*55}")
print("Model Accuracy Summary:")
print(f"{'═'*55}")
print(f"  K-Means : {km_acc:.4f}  ({km_acc*100:.1f}%)")
print(f"  GMM     : {gmm_acc:.4f}  ({gmm_acc*100:.1f}%)")
print(f"  SVM     : {svm_acc:.4f}  ({svm_acc*100:.1f}%)")