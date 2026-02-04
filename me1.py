import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# Task 2 – Risk Assessment & Bias (COMPAS-like assessment export)
# so we define the target as HighRisk = 1 if DecileScore >= 5.
# Protected attribute: Ethnic_Code_Text
# ============================================================

# ----------------------------
# 1) Load data
# ----------------------------
DATA_PATH = "/Users/riya/Documents/pythonProjects/PythonProject_ModelEngineering/compas-scores-raw.csv"  # <-- change if needed
df = pd.read_csv(DATA_PATH)

print("Loaded rows:", len(df))
print("Columns:", df.columns.tolist())

# ----------------------------
# 2) Validate required columns
# ----------------------------
required_cols = ["DecileScore", "Ethnic_Code_Text", "Sex_Code_Text", "Screening_Date", "DateOfBirth"]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

# ----------------------------
# 3) Clean + create target
# ----------------------------
df = df.dropna(subset=required_cols).copy()

# Create binary target HighRisk from DecileScore
df["HighRisk"] = (df["DecileScore"] >= 5).astype(int)
TARGET = "HighRisk"
PROTECTED = "Ethnic_Code_Text"

# ----------------------------
# 4) Feature engineering: Age from DOB & screening date
# ----------------------------
df["Screening_Date"] = pd.to_datetime(df["Screening_Date"], errors="coerce")
df["DateOfBirth"] = pd.to_datetime(df["DateOfBirth"], errors="coerce")
df = df.dropna(subset=["Screening_Date", "DateOfBirth"]).copy()

df["age"] = ((df["Screening_Date"] - df["DateOfBirth"]).dt.days / 365.25).round(1)

# Basic sanity filter
df = df[(df["age"] >= 10) & (df["age"] <= 100)].copy()

# ----------------------------
# 5) Select features (explainable & available)
# Avoid using DecileScore/RawScore as predictors because they're part of the score itself.
# ----------------------------
candidate_features = [
    "Sex_Code_Text",
    "age",
    "LegalStatus",
    "CustodyStatus",
    "MaritalStatus",
    "AssessmentReason",
    "RecSupervisionLevelText",
    "AssessmentType",
    "ScaleSet",
    "Language"
]
FEATURES = [c for c in candidate_features if c in df.columns]

if len(FEATURES) < 2:
    raise ValueError(f"Too few usable features found. Found: {FEATURES}")

X = df[FEATURES].copy()
y = df[TARGET].values
g = df[PROTECTED].astype(str).values

print("\nEthnic group distribution (ALL groups):")
print(pd.Series(g).value_counts())

print("\nOverall HighRisk positive rate:", round(y.mean(), 3))

# ----------------------------
# 6) Train/test split
# ----------------------------
X_train, X_test, y_train, y_test, g_train, g_test = train_test_split(
    X, y, g, test_size=0.2, random_state=42, stratify=y
)

# ----------------------------
# 7) Preprocessing
# ----------------------------
numeric_features = ["age"] if "age" in FEATURES else []
categorical_features = [c for c in FEATURES if c not in numeric_features]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocess = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ----------------------------
# 8) Models + tuning
# ----------------------------
models = {
    "LogisticRegression": (
        LogisticRegression(max_iter=2000, solver="liblinear"),
        {"clf__C": [0.01, 0.1, 1, 10]}
    ),
    "RandomForest": (
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 10, 20]}
    )
}

def overall_metrics(y_true, y_pred):
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0)
    }

def group_error_rates(y_true, y_pred, group_values):
    """
    For each group:
      FPR = FP / (FP + TN)
      FNR = FN / (FN + TP)
    """
    out = []
    for grp in sorted(pd.unique(group_values)):
        idx = (group_values == grp)
        yt = y_true[idx]
        yp = y_pred[idx]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()

        fpr = fp / (fp + tn) if (fp + tn) else np.nan
        fnr = fn / (fn + tp) if (fn + tp) else np.nan

        out.append({"Ethnic_Group": grp, "FPR": fpr, "FNR": fnr, "n": int(idx.sum())})
    return pd.DataFrame(out)

results = []
trained = {}

for name, (base_model, grid) in models.items():
    pipe = Pipeline(steps=[
        ("preprocess", preprocess),
        ("clf", base_model)
    ])

    gs = GridSearchCV(
        pipe,
        param_grid=grid,
        scoring="f1",
        cv=5,
        n_jobs=-1,
        refit=True
    )
    gs.fit(X_train, y_train)

    best = gs.best_estimator_
    trained[name] = best

    y_pred = best.predict(X_test)
    m = overall_metrics(y_test, y_pred)

    results.append({
        "model": name,
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "best_params": gs.best_params_
    })

results_df = pd.DataFrame(results).sort_values("f1", ascending=False)

print("\n=== Overall Performance (Test set) ===")
print(results_df[["model", "precision", "recall", "f1"]].to_string(index=False))

best_model_name = results_df.iloc[0]["model"]
best_model = trained[best_model_name]

yhat_best = best_model.predict(X_test)
fair_df = group_error_rates(y_test, yhat_best, g_test)

print(f"\n=== Fairness (FPR/FNR by ethnicity) – Best model: {best_model_name} ===")
print(fair_df.sort_values('n', ascending=False).to_string(index=False))

# ----------------------------
# 9) GRAPHS (3): line + bar + grouped bar + save correctly
# ----------------------------

def save_fig(filename):
    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches="tight")

# Graph 1 (LINE): HighRisk rate by ethnicity (test set)
rate_df = (
    pd.DataFrame({"Ethnicity": g_test, "HighRisk": y_test})
    .groupby("Ethnicity")["HighRisk"]
    .mean()
    .sort_values()
)

plt.figure(figsize=(12, 6))
plt.plot(rate_df.index.astype(str), rate_df.values, marker="o")
plt.xticks(rotation=30)
plt.ylabel("HighRisk Rate (DecileScore ≥ 5)")
plt.xlabel("Ethnic Group")
plt.title("HighRisk Rate by Ethnicity (Test set)")
save_fig("HighRisk_Rate.png")
plt.show(block=False)


# Graph 2 (BAR): Model comparison (F1)
plt.figure(figsize=(8, 5))
plt.bar(results_df["model"], results_df["f1"])
plt.ylabel("F1-score (test)")
plt.xlabel("Model")
plt.title("Model Comparison (F1-score)")
save_fig("Model_Comparison.png")
plt.show(block=False)


# Graph 3 (GROUPED BAR): Fairness error rates by ethnicity (best model) – ALL groups
fair_plot = fair_df.sort_values("Ethnic_Group").copy()

x = np.arange(len(fair_plot["Ethnic_Group"]))
width = 0.35

plt.figure(figsize=(14, 6))
plt.bar(x - width/2, fair_plot["FPR"].values, width, label="FPR")
plt.bar(x + width/2, fair_plot["FNR"].values, width, label="FNR")
plt.xticks(x, fair_plot["Ethnic_Group"].astype(str).values, rotation=45, ha="right")
plt.ylabel("Rate")
plt.xlabel("Ethnic Group")
plt.title(f"Error Rates by Ethnicity (Best model: {best_model_name})")
plt.legend()
save_fig("Error_Rates_by_Ethnicity.png")
plt.show(block=False)

# Keep all windows open
plt.show(block=True)
