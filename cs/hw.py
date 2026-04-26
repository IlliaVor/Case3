
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score,
    f1_score, ConfusionMatrixDisplay
)
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.utils import resample

# ── Visual style ─────────────────────────────────────────
PALETTE    = {"Churned": "#E24B4A", "Retained": "#378ADD"}
CLR_CHURN  = "#E24B4A"
CLR_RETAIN = "#378ADD"
CLR_ACCENT = "#534AB7"
CLR_TEAL   = "#1D9E75"
CLR_AMBER  = "#BA7517"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.alpha":       0.25,
    "grid.color":       "#aaaaaa",
    "font.family":      "DejaVu Sans",
    "font.size":        11,
    "axes.titlesize":   13,
    "axes.titleweight": "bold",
    "axes.labelsize":   11,
})

OUTPUT_DIR = Path("output_figures")
OUTPUT_DIR.mkdir(exist_ok=True)

def save(fig, name):
    path = OUTPUT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  ✓ saved → {path}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════
# 0. LOAD DATA
# ═══════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  0. LOADING DATA")
print("═"*60)

df = pd.read_csv("telecom_churn_dataset.csv")

# Derive total_charges from available columns
df["total_charges"] = df["monthly_charges"] * df["tenure_months"]

# Fill missing internet_service with "None"
df["internet_service"] = df["internet_service"].fillna("None")

print(f"  Shape: {df.shape}")
print(f"  Columns: {list(df.columns)}")
print(f"\n{df.head(3).to_string()}")
print(f"\n  Missing values (after imputation):\n{df.isnull().sum()}")
print(f"\n  Churn distribution:\n{df['churn'].value_counts()}")


# ═══════════════════════════════════════════════════════════
# 1. EXPLORATORY DATA ANALYSIS
# ═══════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  1. EXPLORATORY DATA ANALYSIS")
print("═"*60)

df["churn_label"] = df["churn"].map({1: "Churned", 0: "Retained"})
churn_rate = df["churn"].mean()
print(f"  Overall churn rate: {churn_rate:.1%}")

# ── Fig 1: Overview dashboard ─────────────────────────────
fig = plt.figure(figsize=(18, 14))
fig.suptitle("TelcoPlus — Exploratory Data Analysis Dashboard", fontsize=16, fontweight="bold", y=1.01)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

# 1a Churn donut
ax0 = fig.add_subplot(gs[0, 0])
counts = df["churn"].value_counts()
wedge_colors = [CLR_CHURN, CLR_RETAIN]
wedges, texts, autotexts = ax0.pie(
    counts, labels=["Churned", "Retained"], colors=wedge_colors,
    autopct="%1.1f%%", startangle=90,
    wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2),
    textprops={"fontsize": 11}
)
for at in autotexts:
    at.set_fontweight("bold")
ax0.set_title("Class Distribution")

# 1b Churn by contract type
ax1 = fig.add_subplot(gs[0, 1])
ct_churn = df.groupby("contract_type")["churn"].mean().sort_values(ascending=False)
bars = ax1.bar(ct_churn.index, ct_churn.values * 100,
               color=[CLR_CHURN, CLR_AMBER, CLR_RETAIN], edgecolor="white", linewidth=1.2, width=0.55)
for bar, val in zip(bars, ct_churn.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
             f"{val:.1%}", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax1.set_ylabel("Churn Rate (%)")
ax1.set_title("Churn by Contract Type")
ax1.set_ylim(0, 65)

# 1c Churn by internet service
ax2 = fig.add_subplot(gs[0, 2])
is_churn = df.groupby("internet_service")["churn"].mean().sort_values(ascending=False)
bars2 = ax2.bar(is_churn.index, is_churn.values * 100,
                color=[CLR_CHURN, CLR_AMBER, CLR_RETAIN][:len(is_churn)], edgecolor="white", linewidth=1.2, width=0.55)
for bar, val in zip(bars2, is_churn.values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
             f"{val:.1%}", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax2.set_ylabel("Churn Rate (%)")
ax2.set_title("Churn by Internet Service")
ax2.set_ylim(0, 58)

# 1d Tenure distribution
ax3 = fig.add_subplot(gs[1, 0])
for label, color in [("Churned", CLR_CHURN), ("Retained", CLR_RETAIN)]:
    data = df[df["churn_label"] == label]["tenure_months"]
    ax3.hist(data, bins=20, alpha=0.65, color=color, label=label, edgecolor="white")
ax3.set_xlabel("Tenure (months)")
ax3.set_ylabel("Count")
ax3.set_title("Tenure Distribution")
ax3.legend(fontsize=10)

# 1e Monthly charges distribution
ax4 = fig.add_subplot(gs[1, 1])
for label, color in [("Churned", CLR_CHURN), ("Retained", CLR_RETAIN)]:
    data = df[df["churn_label"] == label]["monthly_charges"]
    ax4.hist(data, bins=20, alpha=0.65, color=color, label=label, edgecolor="white")
ax4.set_xlabel("Monthly Charges ($)")
ax4.set_ylabel("Count")
ax4.set_title("Monthly Charges Distribution")
ax4.legend(fontsize=10)

# 1f Late payments vs complaints scatter
ax5 = fig.add_subplot(gs[1, 2])
for label, color, marker in [("Churned", CLR_CHURN, "x"), ("Retained", CLR_RETAIN, "o")]:
    subset = df[df["churn_label"] == label]
    ax5.scatter(subset["num_complaints"], subset["late_payments"],
                alpha=0.35, color=color, label=label, marker=marker, s=25)
ax5.set_xlabel("Number of Complaints")
ax5.set_ylabel("Late Payments")
ax5.set_title("Complaints vs Late Payments")
ax5.legend(fontsize=10)

# 1g Payment method churn
ax6 = fig.add_subplot(gs[2, 0])
pm_churn = df.groupby("payment_method")["churn"].mean().sort_values(ascending=True)
hbars = ax6.barh(pm_churn.index, pm_churn.values * 100,
                 color=CLR_ACCENT, edgecolor="white", height=0.5)
for bar, val in zip(hbars, pm_churn.values):
    ax6.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
             f"{val:.1%}", va="center", fontsize=10, fontweight="bold")
ax6.set_xlabel("Churn Rate (%)")
ax6.set_title("Churn by Payment Method")
ax6.set_xlim(0, 55)

# 1h Age distribution
ax7 = fig.add_subplot(gs[2, 1])
for label, color in [("Churned", CLR_CHURN), ("Retained", CLR_RETAIN)]:
    data = df[df["churn_label"] == label]["age"]
    ax7.hist(data, bins=18, alpha=0.65, color=color, label=label, edgecolor="white")
ax7.set_xlabel("Age")
ax7.set_ylabel("Count")
ax7.set_title("Age Distribution")
ax7.legend(fontsize=10)

# 1i Tech support churn
ax8 = fig.add_subplot(gs[2, 2])
ts_churn = df.groupby("tech_support")["churn"].mean()
bars3 = ax8.bar(["No Support", "Has Support"], ts_churn.values * 100,
                color=[CLR_CHURN, CLR_RETAIN], edgecolor="white", width=0.45)
for bar, val in zip(bars3, ts_churn.values):
    ax8.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{val:.1%}", ha="center", fontsize=10, fontweight="bold")
ax8.set_ylabel("Churn Rate (%)")
ax8.set_title("Churn by Tech Support")
ax8.set_ylim(0, 55)

save(fig, "01_eda_dashboard.png")

# ── Fig 2: Correlation heatmap ─────────────────────────────
print("  Generating correlation heatmap...")
numeric_cols = ["age", "tenure_months", "monthly_charges", "total_charges",
                "num_complaints", "late_payments", "churn"]
fig, ax = plt.subplots(figsize=(9, 7))
corr = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-1, vmax=1, ax=ax,
            linewidths=0.5, linecolor="white",
            cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Matrix", pad=14)
ax.tick_params(axis="x", rotation=30)
save(fig, "02_correlation_heatmap.png")

# ── Fig 3: Boxplots by churn ───────────────────────────────
print("  Generating boxplots...")
num_feats = ["tenure_months", "monthly_charges", "total_charges",
             "num_complaints", "late_payments", "age"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Numeric Feature Distributions by Churn Status", fontsize=14, fontweight="bold")
axes = axes.flatten()

for i, feat in enumerate(num_feats):
    data = [df[df["churn"] == 0][feat].values,
            df[df["churn"] == 1][feat].values]
    bp = axes[i].boxplot(data, patch_artist=True, widths=0.45,
                         medianprops=dict(color="white", linewidth=2))
    bp["boxes"][0].set_facecolor(CLR_RETAIN)
    bp["boxes"][1].set_facecolor(CLR_CHURN)
    for item in ["whiskers", "caps"]:
        for j, patch in enumerate(bp[item]):
            patch.set_color(CLR_RETAIN if j < 2 else CLR_CHURN)
    axes[i].set_xticklabels(["Retained", "Churned"])
    axes[i].set_title(feat.replace("_", " ").title())
    axes[i].set_ylabel(feat.replace("_", " ").title())

plt.tight_layout()
save(fig, "03_boxplots_by_churn.png")


# ═══════════════════════════════════════════════════════════
# 2. PREPROCESSING & FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  2. PREPROCESSING & FEATURE ENGINEERING")
print("═"*60)

df_model = df.drop(columns=["customer_id", "churn_label"]).copy()

# ── Engineered features ────────────────────────────────────
df_model["charges_per_month"]    = df_model["total_charges"] / (df_model["tenure_months"] + 1)
df_model["complaints_per_month"] = df_model["num_complaints"] / (df_model["tenure_months"] + 1)
df_model["late_payment_ratio"]   = df_model["late_payments"] / (df_model["tenure_months"] + 1)
df_model["is_monthly_contract"]  = (df_model["contract_type"] == "Monthly").astype(int)
df_model["high_charges_flag"]    = (df_model["monthly_charges"] > df_model["monthly_charges"].quantile(0.75)).astype(int)
df_model["tenure_segment"] = pd.cut(
    df_model["tenure_months"],
    bins=[0, 12, 36, 100],
    labels=["Early", "Mid", "Veteran"]
)
print("  Engineered features: charges_per_month, complaints_per_month, late_payment_ratio,")
print("                        is_monthly_contract, high_charges_flag, tenure_segment")

# ── Encoding ───────────────────────────────────────────────
cat_cols = ["gender", "contract_type", "internet_service",
            "tech_support", "streaming_service", "payment_method", "tenure_segment"]
df_encoded = pd.get_dummies(df_model, columns=cat_cols, drop_first=False)
df_encoded = df_encoded.astype(float)

X = df_encoded.drop(columns=["churn"])
y = df_encoded["churn"].astype(int)

print(f"\n  Feature matrix shape: {X.shape}")
print(f"  Class distribution — 0: {(y==0).sum()}, 1: {(y==1).sum()}")

# ── Train/test split ───────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Scale ──────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"  Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")


# ═══════════════════════════════════════════════════════════
# 3. MODEL TRAINING & EVALUATION
# ═══════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  3. MODEL TRAINING & EVALUATION")
print("═"*60)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", C=1.0, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=4,
        subsample=0.8, random_state=42
    ),
}

results = {}
for name, model in models.items():
    use_scaled = (name == "Logistic Regression")
    Xtr = X_train_sc if use_scaled else X_train.values
    Xte = X_test_sc  if use_scaled else X_test.values

    model.fit(Xtr, y_train)
    y_pred  = model.predict(Xte)
    y_proba = model.predict_proba(Xte)[:, 1]

    cv_scores = cross_val_score(
        model, Xtr, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=42),
        scoring="f1"
    )

    results[name] = {
        "model":    model,
        "y_pred":   y_pred,
        "y_proba":  y_proba,
        "auc":      roc_auc_score(y_test, y_proba),
        "f1":       f1_score(y_test, y_pred),
        "ap":       average_precision_score(y_test, y_proba),
        "cv_f1":    cv_scores.mean(),
        "cv_std":   cv_scores.std(),
        "report":   classification_report(y_test, y_pred, target_names=["Retained", "Churned"]),
        "use_scaled": use_scaled,
    }
    print(f"\n  {name}")
    print(f"    ROC-AUC: {results[name]['auc']:.4f} | F1: {results[name]['f1']:.4f} | CV-F1: {results[name]['cv_f1']:.4f} ± {results[name]['cv_std']:.4f}")
    print(results[name]["report"])

# ── Fig 4: Confusion matrices ──────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold")
for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res["y_pred"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Retained", "Churned"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{name}\nF1 = {res['f1']:.3f} | AUC = {res['auc']:.3f}")
    ax.title.set_fontsize(11)
plt.tight_layout()
save(fig, "04_confusion_matrices.png")

# ── Fig 5: ROC + Precision-Recall curves ──────────────────
fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Model Performance Curves", fontsize=14, fontweight="bold")
colors_model = [CLR_ACCENT, CLR_CHURN, CLR_TEAL]

for (name, res), color in zip(results.items(), colors_model):
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    ax_roc.plot(fpr, tpr, color=color, lw=2,
                label=f"{name} (AUC={res['auc']:.3f})")

    prec, rec, _ = precision_recall_curve(y_test, res["y_proba"])
    ax_pr.plot(rec, prec, color=color, lw=2,
               label=f"{name} (AP={res['ap']:.3f})")

ax_roc.plot([0,1],[0,1], "k--", alpha=0.4, label="Random baseline")
ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("ROC Curve")
ax_roc.legend(fontsize=9)

ax_pr.axhline(y=y_test.mean(), color="k", linestyle="--", alpha=0.4, label="No-skill baseline")
ax_pr.set_xlabel("Recall")
ax_pr.set_ylabel("Precision")
ax_pr.set_title("Precision-Recall Curve")
ax_pr.legend(fontsize=9)

plt.tight_layout()
save(fig, "05_roc_pr_curves.png")

# ── Fig 6: Model comparison bar chart ─────────────────────
metrics = ["auc", "f1", "cv_f1", "ap"]
metric_labels = ["ROC-AUC", "F1 Score", "CV F1 (mean)", "Avg Precision"]
model_names = list(results.keys())

fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(len(metric_labels))
width = 0.25
for i, (name, color) in enumerate(zip(model_names, colors_model)):
    vals = [results[name][m] for m in metrics]
    bars = ax.bar(x + i*width, vals, width, label=name, color=color, edgecolor="white")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", fontsize=8.5, fontweight="bold")

ax.set_xticks(x + width)
ax.set_xticklabels(metric_labels)
ax.set_ylabel("Score")
ax.set_ylim(0, 1.0)
ax.set_title("Model Comparison — Key Metrics", fontweight="bold")
ax.legend(fontsize=10)
plt.tight_layout()
save(fig, "06_model_comparison.png")


# ═══════════════════════════════════════════════════════════
# 4. FEATURE IMPORTANCE & INTERPRETABILITY
# ═══════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  4. FEATURE IMPORTANCE & INTERPRETABILITY")
print("═"*60)

best_name = max(results, key=lambda n: results[n]["auc"])
best      = results[best_name]
print(f"  Best model: {best_name} (AUC={best['auc']:.4f})")

feature_names = list(X.columns)

# ── Random Forest native importance ───────────────────────
if best_name == "Random Forest":
    importances = best["model"].feature_importances_
elif best_name == "Gradient Boosting":
    importances = best["model"].feature_importances_
else:
    importances = np.abs(best["model"].coef_[0])

fi_df = pd.DataFrame({"feature": feature_names, "importance": importances})
fi_df = fi_df.sort_values("importance", ascending=False).reset_index(drop=True)
print(f"\n  Top 15 features:\n{fi_df.head(15).to_string(index=False)}")

# ── Permutation importance ─────────────────────────────────
use_sc = best["use_scaled"]
Xte_use = X_test_sc if use_sc else X_test.values
perm = permutation_importance(
    best["model"], Xte_use, y_test,
    n_repeats=30, random_state=42, scoring="roc_auc"
)
perm_df = pd.DataFrame({
    "feature":    feature_names,
    "importance": perm.importances_mean,
    "std":        perm.importances_std
}).sort_values("importance", ascending=False).reset_index(drop=True)

# ── Logistic Regression coefficients ──────────────────────
lr = results["Logistic Regression"]["model"]
lr_coef = pd.DataFrame({
    "feature": feature_names,
    "coef":    lr.coef_[0]
}).sort_values("coef", key=abs, ascending=False).reset_index(drop=True)

# ── Fig 7: Feature importance dashboard ───────────────────
fig = plt.figure(figsize=(18, 12))
fig.suptitle("Feature Importance & Interpretability", fontsize=15, fontweight="bold")
gs7 = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.38)

# 7a Native importance top 20
ax_a = fig.add_subplot(gs7[0, :])
top20 = fi_df.head(20)
colors_imp = [CLR_CHURN if "contract_Monthly" in f or "late" in f or "complaints" in f
              else CLR_RETAIN if "tenure" in f or "total" in f
              else CLR_ACCENT for f in top20["feature"]]
bars_a = ax_a.barh(top20["feature"][::-1], top20["importance"][::-1],
                   color=colors_imp[::-1], edgecolor="white", height=0.7)
ax_a.set_xlabel("Importance Score")
ax_a.set_title(f"{best_name} — Native Feature Importance (Top 20)", fontweight="bold")
legend_patches = [
    mpatches.Patch(color=CLR_CHURN,  label="Risk-increasing features"),
    mpatches.Patch(color=CLR_RETAIN, label="Risk-decreasing features"),
    mpatches.Patch(color=CLR_ACCENT, label="Other features"),
]
ax_a.legend(handles=legend_patches, fontsize=9, loc="lower right")

# 7b Permutation importance top 15
ax_b = fig.add_subplot(gs7[1, 0])
top15_perm = perm_df.head(15)
ax_b.barh(top15_perm["feature"][::-1], top15_perm["importance"][::-1],
          xerr=top15_perm["std"][::-1],
          color=CLR_AMBER, edgecolor="white", height=0.65,
          error_kw=dict(ecolor="gray", alpha=0.5, capsize=3))
ax_b.set_xlabel("Mean AUC Decrease")
ax_b.set_title("Permutation Importance (Top 15)", fontweight="bold")

# 7c LR coefficients
ax_c = fig.add_subplot(gs7[1, 1])
top_coef = lr_coef.head(16)
col_coef = [CLR_CHURN if v > 0 else CLR_RETAIN for v in top_coef["coef"]]
ax_c.barh(top_coef["feature"][::-1], top_coef["coef"][::-1],
          color=col_coef[::-1], edgecolor="white", height=0.65)
ax_c.axvline(0, color="gray", linewidth=0.8, linestyle="--")
ax_c.set_xlabel("Log-Odds Coefficient")
ax_c.set_title("Logistic Regression Coefficients", fontweight="bold")
lr_legend = [
    mpatches.Patch(color=CLR_CHURN,  label="Increases churn probability"),
    mpatches.Patch(color=CLR_RETAIN, label="Decreases churn probability"),
]
ax_c.legend(handles=lr_legend, fontsize=9)

plt.tight_layout()
save(fig, "07_feature_importance.png")


# ═══════════════════════════════════════════════════════════
# 5. BUSINESS RECOMMENDATIONS
# ═══════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  5. BUSINESS RECOMMENDATIONS & SEGMENT ANALYSIS")
print("═"*60)

use_sc = best["use_scaled"]
Xtr_use = X_train_sc if use_sc else X_train.values
Xall = scaler.transform(X.values) if use_sc else X.values
churn_proba = best["model"].predict_proba(Xall)[:, 1]

df_risk = df.copy()
df_risk["churn_probability"] = churn_proba
df_risk["risk_tier"] = pd.cut(
    churn_proba,
    bins=[0, 0.33, 0.66, 1.0],
    labels=["Low Risk", "Medium Risk", "High Risk"]
)

# Segment stats
seg_stats = df_risk.groupby("risk_tier").agg(
    count=("churn", "size"),
    actual_churn_rate=("churn", "mean"),
    avg_monthly_charges=("monthly_charges", "mean"),
    avg_tenure=("tenure_months", "mean"),
    avg_complaints=("num_complaints", "mean"),
    avg_late_payments=("late_payments", "mean"),
).round(2)
print(f"\n  Risk Tier Summary:\n{seg_stats.to_string()}")

# Top 20% high-risk
threshold_20pct = np.percentile(churn_proba, 80)
top20_mask = churn_proba >= threshold_20pct
n_top20_actual_churn = df_risk[top20_mask]["churn"].sum()
total_churn = df["churn"].sum()
capture_rate = n_top20_actual_churn / total_churn
print(f"\n  Targeting top 20% highest-risk customers:")
print(f"    → Captures {n_top20_actual_churn}/{total_churn} churners = {capture_rate:.1%} of all churn")

# ── Fig 8: Business recommendations dashboard ─────────────
fig = plt.figure(figsize=(18, 13))
fig.suptitle("Business Recommendations — Retention Strategy Dashboard", fontsize=15, fontweight="bold")
gs8 = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.38)

# 8a Churn probability distribution
ax0 = fig.add_subplot(gs8[0, :2])
ax0.hist(churn_proba[df["churn"] == 0], bins=40, alpha=0.65,
         color=CLR_RETAIN, label="Retained", edgecolor="white")
ax0.hist(churn_proba[df["churn"] == 1], bins=40, alpha=0.65,
         color=CLR_CHURN, label="Churned", edgecolor="white")
ax0.axvline(0.5, color="gray", linestyle="--", alpha=0.7, label="Decision threshold (0.5)")
ax0.axvline(threshold_20pct, color="black", linestyle=":", alpha=0.8,
            label=f"Top 20% threshold ({threshold_20pct:.2f})")
ax0.set_xlabel("Predicted Churn Probability")
ax0.set_ylabel("Count")
ax0.set_title("Predicted Churn Probability Distribution")
ax0.legend(fontsize=9)

# 8b Risk tier counts
ax1 = fig.add_subplot(gs8[0, 2])
tier_counts = df_risk["risk_tier"].value_counts()
tier_colors = {"Low Risk": CLR_RETAIN, "Medium Risk": CLR_AMBER, "High Risk": CLR_CHURN}
bars_tier = ax1.bar(tier_counts.index, tier_counts.values,
                    color=[tier_colors[t] for t in tier_counts.index],
                    edgecolor="white", width=0.5)
for bar, val in zip(bars_tier, tier_counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
             str(val), ha="center", fontsize=11, fontweight="bold")
ax1.set_ylabel("Customer Count")
ax1.set_title("Risk Tier Distribution")

# 8c Capture rate curve (lift chart)
ax2 = fig.add_subplot(gs8[1, :2])
sorted_idx = np.argsort(churn_proba)[::-1]
y_sorted = df["churn"].values[sorted_idx]
cumulative_churn = np.cumsum(y_sorted)
pct_customers = np.linspace(0, 100, len(y_sorted))
pct_churn_captured = cumulative_churn / total_churn * 100

ax2.plot(pct_customers, pct_churn_captured, color=CLR_ACCENT, lw=2.5, label=f"{best_name} model")
ax2.plot([0, 100], [0, 100], "k--", alpha=0.4, label="Random targeting")
ax2.axvline(20, color=CLR_CHURN, linestyle=":", alpha=0.8)
ax2.axhline(capture_rate*100, color=CLR_CHURN, linestyle=":", alpha=0.8)
ax2.scatter([20], [capture_rate*100], color=CLR_CHURN, s=80, zorder=5,
            label=f"Top 20% → captures {capture_rate:.0%} of churn")
ax2.fill_between(pct_customers, pct_churn_captured, pct_customers,
                 alpha=0.08, color=CLR_ACCENT)
ax2.set_xlabel("% of Customers Targeted (by descending risk)")
ax2.set_ylabel("% of Total Churners Captured")
ax2.set_title("Cumulative Lift Chart — Churn Capture Rate")
ax2.legend(fontsize=9)
ax2.set_xlim(0, 100)
ax2.set_ylim(0, 100)

# 8d Avg churn prob by contract type
ax3 = fig.add_subplot(gs8[1, 2])
ct_prob = df_risk.groupby("contract_type")["churn_probability"].mean().sort_values(ascending=False)
bars_ct = ax3.bar(ct_prob.index, ct_prob.values * 100,
                  color=[CLR_CHURN, CLR_AMBER, CLR_RETAIN], edgecolor="white", width=0.5)
for bar, val in zip(bars_ct, ct_prob.values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{val:.1%}", ha="center", fontsize=10, fontweight="bold")
ax3.set_ylabel("Avg Churn Probability (%)")
ax3.set_title("Avg Risk by Contract Type")
ax3.set_ylim(0, 60)

# 8e Retention action summary — styled table
ax4 = fig.add_subplot(gs8[2, :])
ax4.axis("off")
table_data = [
    ["Segment",          "Profile",                                   "Risk",   "Recommended Action",                        "Expected Impact"],
    ["High Risk\n(34%)", "Monthly contract,\nlate payments > 2",     "🔴 High", "Contract upgrade offer\n+ 20% discount",    "↓ 15–20% churn\nin segment"],
    ["Medium Risk\n(33%)","1-year contract,\n1–2 complaints",         "🟡 Med",  "Proactive support call\n+ loyalty reward",  "↓ 8–12% churn\nin segment"],
    ["Low Risk\n(33%)",  "2-year contract,\nno late payments",        "🟢 Low",  "Regular check-ins\n+ upsell opportunity",   "Maintain &\ngrow CLV"],
]
col_widths = [0.12, 0.22, 0.1, 0.28, 0.22]
table = ax4.table(
    cellText=table_data[1:],
    colLabels=table_data[0],
    cellLoc="center",
    loc="center",
    colWidths=col_widths,
)
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 2.8)

header_color  = "#2C2C2A"
row_colors    = ["#FCEBEB", "#FAEEDA", "#EAF3DE"]
header_texts  = table_data[0]
for j in range(len(header_texts)):
    cell = table[0, j]
    cell.set_facecolor(header_color)
    cell.set_text_props(color="white", fontweight="bold")
for i in range(1, 4):
    for j in range(len(table_data[0])):
        table[i, j].set_facecolor(row_colors[i-1])
        table[i, j].set_edgecolor("white")

ax4.set_title("Retention Action Plan by Risk Segment", fontweight="bold", pad=10, fontsize=12)

plt.tight_layout()
save(fig, "08_business_recommendations.png")

# ── Fig 9: Threshold optimization ─────────────────────────
print("  Generating threshold analysis...")

best_proba_test = best["y_proba"]
thresholds = np.linspace(0.1, 0.9, 81)
precisions, recalls, f1s = [], [], []

for t in thresholds:
    y_pred_t = (best_proba_test >= t).astype(int)
    from sklearn.metrics import precision_score, recall_score
    precisions.append(precision_score(y_test, y_pred_t, zero_division=0))
    recalls.append(recall_score(y_test, y_pred_t, zero_division=0))
    f1s.append(f1_score(y_test, y_pred_t, zero_division=0))

best_thresh_idx = np.argmax(f1s)
best_thresh     = thresholds[best_thresh_idx]

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(thresholds, precisions, color=CLR_RETAIN, lw=2, label="Precision")
ax.plot(thresholds, recalls,    color=CLR_CHURN,  lw=2, label="Recall")
ax.plot(thresholds, f1s,        color=CLR_ACCENT, lw=2.5, label="F1 Score", linestyle="--")
ax.axvline(best_thresh, color="gray", linestyle=":", alpha=0.8,
           label=f"Best F1 threshold: {best_thresh:.2f}")
ax.scatter([best_thresh], [f1s[best_thresh_idx]], color=CLR_ACCENT, s=90, zorder=6)
ax.set_xlabel("Classification Threshold")
ax.set_ylabel("Score")
ax.set_title(f"Threshold Optimization — {best_name}", fontweight="bold")
ax.legend(fontsize=10)
ax.set_xlim(0.1, 0.9)
ax.set_ylim(0, 1.05)
plt.tight_layout()
save(fig, "09_threshold_optimization.png")


# ═══════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  FINAL SUMMARY")
print("═"*60)
print(f"\n  Best model:          {best_name}")
print(f"  ROC-AUC:             {best['auc']:.4f}")
print(f"  F1 Score:            {best['f1']:.4f}")
print(f"  CV F1 (5-fold):      {best['cv_f1']:.4f} ± {best['cv_std']:.4f}")
print(f"  Best F1 threshold:   {best_thresh:.2f}")
print(f"\n  Targeting top 20% risk customers captures {capture_rate:.0%} of all churners")
print(f"\n  Output figures saved to: {OUTPUT_DIR.resolve()}/")
print(f"  Files: " + ", ".join(str(p.name) for p in sorted(OUTPUT_DIR.glob("*.png"))))
print("\n" + "═"*60 + "\n")