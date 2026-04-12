import pandas as pd
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── 1. Load data ─────────────────────────────────────────────────────────────
df = pd.read_csv("data\\cohort_with_county_context.csv")
df = df.copy()

TARGET_COL      = "n_followup_encounters_90d"
followup_raw    = df[TARGET_COL].copy()
followup_binary = (followup_raw > 0).astype(int)

# ── 2. Significant variables ──────────────────────────────────────────────────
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
df_categorical = df_model.select_dtypes(include=["object", "bool", "category", "str"])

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

# ── 4. PCA → 2D for visualization ────────────────────────────────────────────
print("Running PCA...")
pca           = PCA(n_components=2, random_state=42)
X_pca         = pca.fit_transform(X_scaled)
var_explained = pca.explained_variance_ratio_
print(f"PCA variance explained: PC1={var_explained[0]*100:.1f}% | PC2={var_explained[1]*100:.1f}%")

# Subsample for performance
MAX_PLOT_POINTS = 5000
if len(X_pca) > MAX_PLOT_POINTS:
    idx_sample = np.random.choice(len(X_pca), MAX_PLOT_POINTS, replace=False)
else:
    idx_sample = np.arange(len(X_pca))

X_pca_sample      = X_pca[idx_sample]
followup_sample   = followup_binary.iloc[idx_sample].values

# ── 5. Elbow method ───────────────────────────────────────────────────────────
inertias = []
k_range  = range(2, 10)
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.figure(facecolor="#0f1117")
plt.gca().set_facecolor("#1a1d27")
plt.plot(k_range, inertias, marker="o", color="#00c9a7", linewidth=2)
plt.xlabel("Number of clusters (k)", color="#aaaaaa")
plt.ylabel("Inertia", color="#aaaaaa")
plt.title("Elbow Method — Optimal k", color="white", fontweight="bold")
plt.tick_params(colors="#aaaaaa")
plt.savefig("elbow.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.show()
print("✅ Elbow plot saved to elbow.png")

# ── 5. K-Means ────────────────────────────────────────────────────────────────────
print("Running K-Means...")
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)  # instead of GaussianMixture
labels = kmeans.fit_predict(X_scaled)

temp_df       = pd.DataFrame({"cluster": labels, "followup": followup_binary.values})
followup_rate = temp_df.groupby("cluster")["followup"].mean()
no_f_cluster  = followup_rate.idxmin()
yes_f_cluster = followup_rate.idxmax()
label_map     = {no_f_cluster: "No Followup", yes_f_cluster: "Followup"}

kmeans_labels_sample = pd.Series(labels).iloc[idx_sample].map(label_map).values
acc = accuracy_score(
    followup_binary.values,
    pd.Series(labels).map({no_f_cluster: 0, yes_f_cluster: 1}).values
)
print(f"K-Means accuracy: {acc:.4f} ({acc*100:.1f}%)")

# ── 6. SVM (trained on 2D PCA for visualization) ─────────────────────────────
print("Training SVM (this may take a moment)...")
svm = SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42)
svm.fit(X_pca_sample, followup_sample)

# Decision boundary mesh
x_min, x_max = X_pca[:, 0].min() - 0.5, X_pca[:, 0].max() + 0.5
y_min, y_max = X_pca[:, 1].min() - 0.5, X_pca[:, 1].max() + 0.5
xx, yy       = np.meshgrid(np.linspace(x_min, x_max, 300),
                            np.linspace(y_min, y_max, 300))
Z = svm.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
print("SVM decision boundary computed.")

# ── 7. Build plot dataframe ───────────────────────────────────────────────────
plot_df = pd.DataFrame({
    "PC1":        X_pca_sample[:, 0],
    "PC2":        X_pca_sample[:, 1],
    "kmeans_label":  kmeans_labels_sample,
    "actual":     pd.Series(followup_sample).map({0: "No Followup", 1: "Followup"}).values
})

# ── 8. Plot ───────────────────────────────────────────────────────────────────
COLORS = {"Followup": "#00c9a7", "No Followup": "#ff6b6b"}
ALPHA  = 0.45
SIZE   = 8

fig, axes = plt.subplots(1, 3, figsize=(24, 7))
fig.patch.set_facecolor("#0f1117")

for ax in axes:
    ax.set_facecolor("#1a1d27")
    ax.tick_params(colors="#aaaaaa", labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333344")

# ── Left: kmeans clusters ────────────────────────────────────────────────────────
for lbl, color in COLORS.items():
    mask = plot_df["kmeans_label"] == lbl
    axes[0].scatter(
        plot_df.loc[mask, "PC1"], plot_df.loc[mask, "PC2"],
        c=color, alpha=ALPHA, s=SIZE, linewidths=0, label=lbl
    )

# kmeans centroids in PCA space
centroids_pca = pca.transform(kmeans.cluster_centers_)
for cluster_id, (cx, cy) in enumerate(centroids_pca):
    lbl   = label_map[cluster_id]
    color = COLORS[lbl]
    axes[0].scatter(cx, cy, c=color, s=200, marker="X",
                    edgecolors="white", linewidths=1.5, zorder=5)
    axes[0].annotate(f"{lbl}\ncentroid", (cx, cy),
                     textcoords="offset points", xytext=(8, 6),
                     fontsize=8, color=color, fontweight="bold")

axes[0].set_title(f"K-Means Clusters (accuracy: {acc*100:.1f}%)",
                  color="white", fontsize=13, pad=12, fontweight="bold")
axes[0].set_xlabel(f"PC1 ({var_explained[0]*100:.1f}% variance)", color="#aaaaaa", fontsize=10)
axes[0].set_ylabel(f"PC2 ({var_explained[1]*100:.1f}% variance)", color="#aaaaaa", fontsize=10)
axes[0].legend(handles=[mpatches.Patch(color=c, label=l) for l, c in COLORS.items()],
               facecolor="#1a1d27", edgecolor="#333344", labelcolor="white", fontsize=9)

# ── Middle: SVM decision boundary ────────────────────────────────────────────
axes[1].contourf(xx, yy, Z, levels=50, cmap="RdYlGn", alpha=0.4)
axes[1].contour(xx, yy, Z, levels=[0.5], colors="white", linewidths=1.5, linestyles="--")

for lbl, color in COLORS.items():
    mask = plot_df["actual"] == lbl
    axes[1].scatter(
        plot_df.loc[mask, "PC1"], plot_df.loc[mask, "PC2"],
        c=color, alpha=ALPHA, s=SIZE, linewidths=0, label=lbl
    )

axes[1].set_title("SVM Decision Boundary",
                  color="white", fontsize=13, pad=12, fontweight="bold")
axes[1].set_xlabel(f"PC1 ({var_explained[0]*100:.1f}% variance)", color="#aaaaaa", fontsize=10)
axes[1].set_ylabel(f"PC2 ({var_explained[1]*100:.1f}% variance)", color="#aaaaaa", fontsize=10)
axes[1].legend(handles=[mpatches.Patch(color=c, label=l) for l, c in COLORS.items()],
               facecolor="#1a1d27", edgecolor="#333344", labelcolor="white", fontsize=9)
axes[1].text(x_min + 0.2, y_max - 0.3, "← Predicted\nNo Followup",
             color="#ff6b6b", fontsize=8, fontweight="bold")
axes[1].text(x_max - 2.5, y_max - 0.3, "Predicted\nFollowup →",
             color="#00c9a7", fontsize=8, fontweight="bold")

# ── Right: actual followup labels ─────────────────────────────────────────────
for lbl, color in COLORS.items():
    mask = plot_df["actual"] == lbl
    axes[2].scatter(
        plot_df.loc[mask, "PC1"], plot_df.loc[mask, "PC2"],
        c=color, alpha=ALPHA, s=SIZE, linewidths=0, label=lbl
    )

axes[2].set_title("Actual Followup Labels",
                  color="white", fontsize=13, pad=12, fontweight="bold")
axes[2].set_xlabel(f"PC1 ({var_explained[0]*100:.1f}% variance)", color="#aaaaaa", fontsize=10)
axes[2].set_ylabel(f"PC2 ({var_explained[1]*100:.1f}% variance)", color="#aaaaaa", fontsize=10)
axes[2].legend(handles=[mpatches.Patch(color=c, label=l) for l, c in COLORS.items()],
               facecolor="#1a1d27", edgecolor="#333344", labelcolor="white", fontsize=9)

fig.suptitle(
    "Patient Followup Analysis — K-Means Clustering | SVM Boundary | Actual Labels\n"
    f"PCA Projection ({var_explained[0]*100:.1f}% + {var_explained[1]*100:.1f}% = "
    f"{sum(var_explained)*100:.1f}% variance explained)",
    color="white", fontsize=14, fontweight="bold", y=1.02
)

plt.tight_layout()
plt.savefig("kmeans_svm_actual_clusters.png", dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.show()
print("✅ Plot saved to kmeans_svm_actual_clusters.png")