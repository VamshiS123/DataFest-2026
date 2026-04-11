import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import statsmodels.api as sm
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("cohort_with_county_context.csv")

# ── Boolean columns ───────────────────────────────────────────────────────────
bool_cols = [
    "had_prior_cardiac_dx",
    "had_prior_hypertension_dx",
    "had_prior_diabetes_dx",
    "index_is_ed_visit",
    "index_is_urgent_care",
    "index_is_primary_care",
    "index_is_cardiology",
    "index_is_imaging",
    "index_resulted_in_admission",
    "mychart_activated",
    "outcome_received_cardiac_workup",
]
for col in bool_cols:
    if df[col].dtype == object:
        df[col] = df[col].map({"TRUE": 1, "FALSE": 0, "True": 1, "False": 0})
    else:
        df[col] = df[col].astype(float)

# ── Rural/urban ───────────────────────────────────────────────────────────────
if df["is_rural_county"].dtype == object:
    df["is_rural_county"] = df["is_rural_county"].apply(
        lambda v: 0 if str(v).lower().startswith("metro") or str(v).lower() == "false" else 1
    )
else:
    df["is_rural_county"] = df["is_rural_county"].astype(float)

df["is_urban_county"] = (1 - df["is_rural_county"]).astype(float)

# ── Clean sex column — keep only Male/Female, drop everything else ────────────
df["sex_clean"] = df["sex_assigned_at_birth"].apply(
    lambda v: v if str(v).strip().lower() in ("male", "female") else np.nan
)

# ── Scale census population to per 1000 ──────────────────────────────────────
df["census_block_population"] = df["census_block_population"] / 1000

# ── Features ──────────────────────────────────────────────────────────────────
X = df[[
    "patient_age_group",
    "sex_clean",                  # uses cleaned column — NaN rows dropped later
    "smoking_status_clean",
    "had_prior_cardiac_dx",
    "had_prior_hypertension_dx",
    "had_prior_diabetes_dx",
    "index_is_ed_visit",
    "index_is_urgent_care",
    "index_is_primary_care",
    "index_is_imaging",
    "census_block_population",
    "is_rural_county",
    "is_urban_county",
]].copy()

y = df["outcome_received_cardiac_workup"]

X = pd.get_dummies(X, drop_first=True).astype(float)

# ── Drop any dummy that encodes "choosing not to disclose" / unknown sex ──────
disclose_cols = [c for c in X.columns if any(
    kw in c.lower() for kw in ["choosing", "not to disclose", "unknown", "unspecified", "other"]
)]
if disclose_cols:
    print(f"Dropping disclosure/unknown sex dummies: {disclose_cols}")
    X = X.drop(columns=disclose_cols)

# ── Drop constant columns ─────────────────────────────────────────────────────
constant_cols = [col for col in X.columns if X[col].nunique() <= 1]
if constant_cols:
    print(f"Dropping constant columns: {constant_cols}")
    X = X.drop(columns=constant_cols)

# ── Align and drop NaNs ───────────────────────────────────────────────────────
combined = pd.concat([X, y], axis=1).dropna()
X = combined.drop(columns=["outcome_received_cardiac_workup"])
y = combined["outcome_received_cardiac_workup"]

# ── Drop perfectly separated columns ─────────────────────────────────────────
print("\n── Separation diagnostics ──")
print(f"Outcome counts:\n{y.value_counts()}\n")

cols_to_drop = []
for col in X.columns:
    if X[col].nunique() <= 2:
        ct = pd.crosstab(X[col], y)
        if (ct.values == 0).any():
            print(f"PERFECT SEPARATION → dropping '{col}'")
            print(ct, "\n")
            cols_to_drop.append(col)

if cols_to_drop:
    X = X.drop(columns=cols_to_drop)
    print(f"Dropped: {cols_to_drop}\n")
else:
    print("No perfect separation found.\n")

# ── Drop collinear columns via QR ─────────────────────────────────────────────
def drop_collinear(X, threshold=1e-10):
    _, R = np.linalg.qr(X.values)
    diag = np.abs(np.diag(R))
    keep_mask = diag > threshold
    dropped = [col for col, keep in zip(X.columns, keep_mask) if not keep]
    if dropped:
        print(f"Dropping collinear columns (QR): {dropped}\n")
    return X.loc[:, keep_mask]

X = drop_collinear(X)
X = sm.add_constant(X)
X = drop_collinear(X)

# ── Fit ───────────────────────────────────────────────────────────────────────
model = sm.Logit(y, X).fit(maxiter=200)
print(model.summary())

# ── Odds ratios ───────────────────────────────────────────────────────────────
params = model.params
conf   = model.conf_int()
pvals  = model.pvalues

or_df = pd.DataFrame({
    "feature":  params.index,
    "OR":       np.exp(params),
    "CI_lower": np.exp(conf[0]),
    "CI_upper": np.exp(conf[1]),
    "pval":     pvals,
}).sort_values("OR")

or_df = or_df[or_df["feature"] != "const"].reset_index(drop=True)

# ── Clean labels ──────────────────────────────────────────────────────────────
def clean_label(name):
    label_map = {
        "had_prior_cardiac_dx":      "Prior cardiac diagnosis",
        "had_prior_hypertension_dx": "Prior hypertension",
        "had_prior_diabetes_dx":     "Prior diabetes",
        "index_is_ed_visit":         "Visit type: ED",
        "index_is_urgent_care":      "Visit type: Urgent Care",
        "index_is_primary_care":     "Visit type: Primary Care",
        "index_is_imaging":          "Visit type: Imaging",
        "census_block_population":   "Census block population (per 1k)",
        "is_rural_county":           "Rural county",
        "is_urban_county":           "Urban county",
        "sex_clean_Male":            "Sex: Male",
        "sex_clean_Female":          "Sex: Female",
    }
    if name in label_map:
        return label_map[name]
    for key, val in label_map.items():
        if name.startswith(key + "_"):
            suffix = name[len(key)+1:].replace("_", " ").title()
            return f"{val}: {suffix}"
    return name.replace("_", " ").title()

or_df["label"]       = or_df["feature"].apply(clean_label)
or_df["stars"]       = or_df["pval"].apply(lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "")
or_df["significant"] = or_df["pval"] < 0.05
or_df["color"]       = or_df.apply(lambda r: "#b0b8c1" if not r["significant"] else ("#e05c5c" if r["OR"] > 1 else "#4a90d9"), axis=1)

print("\nOdds Ratios:")
print(or_df[["label", "OR", "CI_lower", "CI_upper", "pval"]].to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
# PLOT
# ══════════════════════════════════════════════════════════════════════════════

BG       = "#0f1117"
PANEL_BG = "#1a1d27"
GRID     = "#2a2d3a"
TEXT     = "#e8eaf0"
SUBTEXT  = "#8b90a0"
ACCENT   = "#f0c040"

n = len(or_df)
fig_height = max(8, n * 0.52 + 3)
TOP_PAD = 1.1

fig, ax = plt.subplots(figsize=(13, fig_height + TOP_PAD), facecolor=BG)
ax.set_facecolor(PANEL_BG)

for i in range(n):
    ax.axhspan(i - 0.45, i + 0.45,
               color="#ffffff" if i % 2 == 0 else PANEL_BG,
               alpha=0.03, zorder=0)

ax.axvline(x=1, color=ACCENT, linewidth=1.2, linestyle="--", alpha=0.7, zorder=2)
ax.text(1, n - 0.1, "No effect", color=ACCENT, fontsize=7.5,
        ha="center", va="bottom", alpha=0.8, style="italic")

for xg in [0.5, 1.5, 2, 3, 4]:
    ax.axvline(x=xg, color=GRID, linewidth=0.6, linestyle=":", alpha=0.6, zorder=1)

for i, row in or_df.iterrows():
    color = row["color"]
    sig   = row["significant"]
    alpha = 1.0 if sig else 0.5

    ax.plot([row["CI_lower"], row["CI_upper"]], [i, i],
            color=color, linewidth=2.2 if sig else 1.2,
            alpha=alpha, zorder=3, solid_capstyle="round")

    for x_cap in [row["CI_lower"], row["CI_upper"]]:
        ax.plot([x_cap, x_cap], [i - 0.18, i + 0.18],
                color=color, linewidth=1.5, alpha=alpha, zorder=3)

    ax.scatter(row["OR"], i, color=color, s=90 if sig else 50,
               zorder=5, edgecolors="white" if sig else color,
               linewidths=1.2 if sig else 0)

    x_label = max(row["CI_upper"], row["OR"]) + 0.04
    ax.text(x_label, i, f'{row["OR"]:.2f}{row["stars"]}',
            va="center", ha="left", fontsize=8,
            color=TEXT if sig else SUBTEXT,
            fontweight="bold" if sig else "normal")

ax.set_yticks(range(n))
ax.set_yticklabels(or_df["label"], fontsize=9, color=TEXT)
ax.tick_params(axis="y", length=0, pad=8)

ax.set_xlabel("Odds Ratio", fontsize=10, color=SUBTEXT, labelpad=10)
ax.tick_params(axis="x", colors=SUBTEXT, labelsize=8)
ax.spines[:].set_visible(False)
ax.xaxis.set_tick_params(width=0)

fig.suptitle(
    "Predictors of Receiving a Cardiac Workup",
    x=0.05, ha="left",
    fontsize=15, fontweight="bold", color=TEXT,
    y=0.995,
)
fig.text(
    0.05, 0.972,
    "Logistic regression  ·  odds ratios with 95% CI  ·  dot size reflects significance",
    fontsize=8, color=SUBTEXT, va="top", style="italic", ha="left",
)

legend_elements = [
    mpatches.Patch(color="#e05c5c", label="Increases odds  (p < 0.05)"),
    mpatches.Patch(color="#4a90d9", label="Decreases odds  (p < 0.05)"),
    mpatches.Patch(color="#b0b8c1", label="Not significant  (p ≥ 0.05)"),
]
ax.legend(handles=legend_elements, loc="lower right",
          frameon=True, framealpha=0.15,
          facecolor=PANEL_BG, edgecolor=GRID,
          fontsize=8, labelcolor=TEXT)

fig.text(0.97, 0.008, "* p<0.05   ** p<0.01   *** p<0.001",
         fontsize=7.5, color=SUBTEXT, ha="right", va="bottom", style="italic")

plt.tight_layout(rect=[0, 0.01, 1, 0.94])
plt.savefig("cardiac_workup_forest_plot.png", dpi=180, bbox_inches="tight",
            facecolor=BG)
plt.show()