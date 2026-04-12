import pandas as pd
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings("ignore")

# ── 1. Load data ─────────────────────────────────────────────────────────────
df = pd.read_csv("data\\cohort_with_county_context.csv")
df = df.copy()

TARGET_COL      = "n_followup_encounters_90d"
followup_raw    = df[TARGET_COL].copy()
followup_binary = (followup_raw > 0).astype(int)

# ── 2. Selected variables ─────────────────────────────────────────────────────
SIGNIFICANT_VARS = [
    "n_encounters_prior_180d",
    "patient_age_bin_at_index",
    "census_block_population",
    "sex_assigned_at_birth",
    "omb_race",
    "omb_ethnicity",
]
SIGNIFICANT_VARS = [v for v in SIGNIFICANT_VARS if v in df.columns]
print(f"Using {len(SIGNIFICANT_VARS)} variables: {SIGNIFICANT_VARS}")

# ── 3. Encode, impute, scale ──────────────────────────────────────────────────
df_model       = df[SIGNIFICANT_VARS].copy()
df_numeric     = df_model.select_dtypes(include=[np.number])
df_categorical = df_model.select_dtypes(include=["object", "bool", "category"])

df_encoded = df_categorical.copy()
for col in df_encoded.columns:
    le = LabelEncoder()
    df_encoded[col] = df_encoded[col].fillna("missing").astype(str)
    df_encoded[col] = le.fit_transform(df_encoded[col])

df_model      = pd.concat([df_numeric, df_encoded], axis=1)
kept_mask     = ~np.all(np.isnan(df_model.values), axis=0)
df_model      = df_model.loc[:, kept_mask]
feature_names = df_model.columns.tolist()

imputer   = SimpleImputer(strategy="mean")
X_imputed = imputer.fit_transform(df_model)

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

print(f"Class balance — Followup: {followup_binary.sum():,} | "
      f"No Followup: {(followup_binary==0).sum():,}")

# ── 4. PCA ────────────────────────────────────────────────────────────────────
print("Running PCA...")

# 5-component PCA for primary GMM (capped at number of features)
n_pca_5      = min(5, len(feature_names))
pca_5        = PCA(n_components=n_pca_5, random_state=42)
X_pca_5      = pca_5.fit_transform(X_scaled)
X_pca_5_norm = StandardScaler().fit_transform(X_pca_5)

# 2-component PCA for visualization
pca_2         = PCA(n_components=2, random_state=42)
X_pca_2       = pca_2.fit_transform(X_scaled)
var_explained = pca_2.explained_variance_ratio_

print(f"2D PCA variance: PC1={var_explained[0]*100:.1f}% | PC2={var_explained[1]*100:.1f}%")
print(f"{n_pca_5}D PCA cumulative variance: {pca_5.explained_variance_ratio_.sum()*100:.1f}%")

# ── 5. PRIMARY GMM: nD PCA, full covariance ───────────────────────────────────
print(f"Running primary GMM ({n_pca_5}D, full covariance)...")
gmm_5d    = GaussianMixture(n_components=2, covariance_type="full",
                             random_state=42, n_init=20)
labels_5d = gmm_5d.fit_predict(X_pca_5_norm)

temp_df       = pd.DataFrame({"cluster": labels_5d, "followup": followup_binary.values})
followup_rate = temp_df.groupby("cluster")["followup"].mean()
no_f_cluster  = int(followup_rate.idxmin())
yes_f_cluster = int(followup_rate.idxmax())
label_map     = {no_f_cluster: "No Followup", yes_f_cluster: "Followup"}

predicted_binary = pd.Series(labels_5d).map({no_f_cluster: 0, yes_f_cluster: 1}).values
acc = accuracy_score(followup_binary.values, predicted_binary)

print(f"Primary GMM accuracy: {acc:.4f} ({acc*100:.1f}%)")
print(f"  Followup cluster     followup rate: {followup_rate[yes_f_cluster]:.2%}")
print(f"  No Followup cluster  followup rate: {followup_rate[no_f_cluster]:.2%}")

# ── 6. VIZ GMM: 2D PCA, for clean decision boundary ─────────────────────────
print("Running visualization GMM (2D, full covariance)...")
sc_2d      = StandardScaler().fit(X_pca_2)
X_pca_2_sc = sc_2d.transform(X_pca_2)

gmm_2d     = GaussianMixture(n_components=2, covariance_type="full",
                              random_state=42, n_init=20)
gmm_2d.fit(X_pca_2_sc)

labels_2d  = gmm_2d.predict(X_pca_2_sc)
temp_2d    = pd.DataFrame({"cluster": labels_2d, "followup": followup_binary.values})
rate_2d    = temp_2d.groupby("cluster")["followup"].mean()
yes_f_2d   = int(rate_2d.idxmax())

# ── 7. Decision boundary mesh ─────────────────────────────────────────────────
print("Computing decision boundary mesh...")
pad   = 0.6
x_min = X_pca_2[:, 0].min() - pad;  x_max = X_pca_2[:, 0].max() + pad
y_min = X_pca_2[:, 1].min() - pad;  y_max = X_pca_2[:, 1].max() + pad

xx, yy   = np.meshgrid(np.linspace(x_min, x_max, 400),
                        np.linspace(y_min, y_max, 400))
mesh_sc  = sc_2d.transform(np.c_[xx.ravel(), yy.ravel()])
Z_proba  = gmm_2d.predict_proba(mesh_sc)[:, yes_f_2d].reshape(xx.shape)

print(f"Probability surface range: {Z_proba.min():.4f} – {Z_proba.max():.4f}")

# ── 8. Cluster sizes & summary ────────────────────────────────────────────────
df["cluster"]               = labels_5d
df["cluster_label"]         = pd.Series(labels_5d).map(label_map).values
df["actual_followup_count"] = followup_raw.values

print(f"\n{'═'*55}")
print("Cluster Sizes:")
print(df["cluster_label"].value_counts().to_string())

print(f"\n{'═'*55}")
print("Actual Followup Counts by Cluster:")
print(df.groupby("cluster_label")["actual_followup_count"].describe().round(2).to_string())

print("\nPatients with 0 followups per cluster:")
print(df[df["actual_followup_count"] == 0].groupby("cluster_label").size().to_string())
print("\nPatients with 1+ followups per cluster:")
print(df[df["actual_followup_count"] > 0].groupby("cluster_label").size().to_string())

# ── 9. Top 5 variables per cluster ───────────────────────────────────────────
sc_pca5            = StandardScaler().fit(X_pca_5)
centroids_pca5_raw = sc_pca5.inverse_transform(gmm_5d.means_)
centroids_original = scaler.inverse_transform(
    pca_5.inverse_transform(centroids_pca5_raw)
)
global_mean = X_imputed.mean(axis=0)
global_std  = X_imputed.std(axis=0)

print(f"\n{'═'*55}")
for cluster_id in range(2):
    lbl      = label_map[cluster_id]
    centroid = centroids_original[cluster_id]
    devs     = np.abs(centroid - global_mean) / (global_std + 1e-9)
    top5     = np.argsort(devs)[::-1][:5]

    print(f"\n📌 {lbl} — Top 5 Defining Variables:")
    print(f"  {'Variable':<35} {'Cluster Mean':>13} {'Global Mean':>12} {'Deviation':>10}")
    print("  " + "-"*72)
    for idx in top5:
        print(f"  {feature_names[idx]:<35} {centroid[idx]:>13.3f} "
              f"{global_mean[idx]:>12.3f} {devs[idx]:>10.3f}")

# ── 10. Build plot dataframe ──────────────────────────────────────────────────
MAX_PLOT_POINTS = 5000
rng        = np.random.default_rng(42)
idx_sample = rng.choice(len(X_pca_2), min(MAX_PLOT_POINTS, len(X_pca_2)), replace=False)

plot_df = pd.DataFrame({
    "PC1":       X_pca_2[idx_sample, 0],
    "PC2":       X_pca_2[idx_sample, 1],
    "gmm_label": pd.Series(labels_5d).iloc[idx_sample].map(label_map).values,
    "actual":    followup_binary.iloc[idx_sample]
                     .map({0: "No Followup", 1: "Followup"}).values,
})

# ── 11. Visualization ─────────────────────────────────────────────────────────
print("Generating visualization...")

COLORS   = {"Followup": "#00e5b0", "No Followup": "#ff4d6d"}
BG_DARK  = "#080c14"
BG_PANEL = "#0d1220"
GRID_CLR = "#1a2035"
TEXT_CLR = "#c8d0e8"

cmap_prob = LinearSegmentedColormap.from_list(
    "followup_prob", ["#ff4d6d", "#1c1f3a", "#00e5b0"], N=256
)

fig  = plt.figure(figsize=(22, 8), facecolor=BG_DARK)
gs   = gridspec.GridSpec(1, 3, figure=fig, wspace=0.07,
                          left=0.04, right=0.97, top=0.87, bottom=0.10)
axes = [fig.add_subplot(gs[i]) for i in range(3)]

ALPHA = 0.45
SIZE  = 7

for ax in axes:
    ax.set_facecolor(BG_PANEL)
    ax.tick_params(colors=TEXT_CLR, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_CLR)
        spine.set_linewidth(0.8)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, color=GRID_CLR, linewidth=0.4, alpha=0.6)

# ─── Panel 1: GMM predicted clusters ─────────────────────────────────────────
ax = axes[0]

ax.contourf(xx, yy, Z_proba, levels=40, cmap=cmap_prob, alpha=0.18, zorder=1)
ax.contour(xx, yy, Z_proba, levels=[0.5],
           colors="white", linewidths=1.8, linestyles="--", zorder=2, alpha=0.85)

for lbl, color in COLORS.items():
    mask = plot_df["gmm_label"] == lbl
    ax.scatter(plot_df.loc[mask, "PC1"], plot_df.loc[mask, "PC2"],
               c=color, alpha=ALPHA, s=SIZE, linewidths=0, zorder=3, label=lbl)

centroids_2d = pca_2.transform(scaler.transform(centroids_original))
for cluster_id, (cx, cy) in enumerate(centroids_2d):
    lbl   = label_map[cluster_id]
    color = COLORS[lbl]
    ax.scatter(cx, cy, c=color, s=240, marker="X",
               edgecolors="white", linewidths=1.8, zorder=6)
    ax.annotate(f"{lbl}\ncentroid", (cx, cy),
                textcoords="offset points", xytext=(9, 7),
                fontsize=7.5, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_DARK,
                          edgecolor=color, alpha=0.75, linewidth=0.8))

ax.set_title(f"GMM Predicted Clusters\nAccuracy vs actual: {acc*100:.1f}%",
             color="white", fontsize=12, fontweight="bold", pad=10)
ax.set_xlabel(f"PC1  ({var_explained[0]*100:.1f}% variance)", color=TEXT_CLR, fontsize=9)
ax.set_ylabel(f"PC2  ({var_explained[1]*100:.1f}% variance)", color=TEXT_CLR, fontsize=9)
ax.legend(handles=[mpatches.Patch(color=c, label=l) for l, c in COLORS.items()],
          facecolor=BG_DARK, edgecolor=GRID_CLR, labelcolor=TEXT_CLR,
          fontsize=8, loc="upper right", framealpha=0.85)
ax.text(0.03, 0.04, f"n = {len(plot_df):,} (sample)",
        transform=ax.transAxes, color=TEXT_CLR, fontsize=7.5, alpha=0.7)

# ─── Panel 2: Probability surface ────────────────────────────────────────────
ax = axes[1]

surf = ax.contourf(xx, yy, Z_proba, levels=80, cmap=cmap_prob, alpha=0.88, zorder=1)
ax.contour(xx, yy, Z_proba, levels=[0.3, 0.5, 0.7],
           colors=["#ff4d6d", "white", "#00e5b0"],
           linewidths=[1.2, 2.2, 1.2], linestyles=["--", "-", "--"],
           zorder=2, alpha=0.9)

for lbl, color in COLORS.items():
    mask = plot_df["actual"] == lbl
    ax.scatter(plot_df.loc[mask, "PC1"], plot_df.loc[mask, "PC2"],
               c=color, alpha=0.18, s=5, linewidths=0, zorder=3)

cb = fig.colorbar(surf, ax=ax, fraction=0.038, pad=0.02,
                  ticks=[0.0, 0.25, 0.5, 0.75, 1.0])
cb.set_label("P(Followup)", color=TEXT_CLR, fontsize=8.5)
cb.ax.yaxis.set_tick_params(color=TEXT_CLR, labelsize=7.5)
plt.setp(cb.ax.yaxis.get_ticklabels(), color=TEXT_CLR)
cb.outline.set_edgecolor(GRID_CLR)

ax.text(0.03, 0.96, "← Lower\nP(Followup)",
        transform=ax.transAxes, color="#ff4d6d",
        fontsize=8, fontweight="bold", va="top", alpha=0.9)
ax.text(0.97, 0.96, "Higher\nP(Followup) →",
        transform=ax.transAxes, color="#00e5b0",
        fontsize=8, fontweight="bold", va="top", ha="right", alpha=0.9)

ax.set_title("GMM Probability Surface\n(Decision Boundary at p = 0.50)",
             color="white", fontsize=12, fontweight="bold", pad=10)
ax.set_xlabel(f"PC1  ({var_explained[0]*100:.1f}% variance)", color=TEXT_CLR, fontsize=9)
ax.set_ylabel(f"PC2  ({var_explained[1]*100:.1f}% variance)", color=TEXT_CLR, fontsize=9)

# ─── Panel 3: Actual followup labels ──────────────────────────────────────────
ax = axes[2]

for lbl, color in COLORS.items():
    mask = plot_df["actual"] == lbl
    ax.scatter(plot_df.loc[mask, "PC1"], plot_df.loc[mask, "PC2"],
               c=color, alpha=ALPHA, s=SIZE, linewidths=0, zorder=3,
               label=f"{lbl}  (n={mask.sum():,})")

ax.set_title("Actual Followup Labels\n(Ground Truth)",
             color="white", fontsize=12, fontweight="bold", pad=10)
ax.set_xlabel(f"PC1  ({var_explained[0]*100:.1f}% variance)", color=TEXT_CLR, fontsize=9)
ax.set_ylabel(f"PC2  ({var_explained[1]*100:.1f}% variance)", color=TEXT_CLR, fontsize=9)
ax.legend(facecolor=BG_DARK, edgecolor=GRID_CLR, labelcolor=TEXT_CLR,
          fontsize=8, loc="upper right", framealpha=0.85)

n_followup   = (followup_binary == 1).sum()
n_nofollowup = (followup_binary == 0).sum()
ax.text(0.03, 0.04,
        f"Total: {len(followup_binary):,}  |  "
        f"Followup: {n_followup:,}  |  No Followup: {n_nofollowup:,}",
        transform=ax.transAxes, color=TEXT_CLR, fontsize=7, alpha=0.75)

# ─── Title & subtitle ─────────────────────────────────────────────────────────
fig.suptitle("Patient Cardiac Followup — Gaussian Mixture Model Clustering",
             color="white", fontsize=15, fontweight="bold", y=0.97)
fig.text(0.5, 0.915,
         f"Variables: {', '.join(SIGNIFICANT_VARS)}  |  "
         f"GMM: full covariance · {n_pca_5}D PCA · n_init=20  |  "
         f"2D variance explained: {sum(var_explained)*100:.1f}%",
         ha="center", color=TEXT_CLR, fontsize=8.5, alpha=0.8,
         wrap=True)

plt.savefig("gmm_clustering_final.png", dpi=160, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.show()
print("✅ Plot saved to gmm_clustering_final.png")

# ── 12. Save outputs ──────────────────────────────────────────────────────────
df.to_csv("gmm_patient_clusters.csv", index=False)
print("✅ Cluster assignments saved to gmm_patient_clusters.csv")