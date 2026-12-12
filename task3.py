# Telecom Customer Churn Prediction
#Random Forest vs. XGBoost, each with **SMOTE** and with **class weighting**. Target: ROC-AUC above 0.80.

#SMOTE runs inside an `imblearn` pipeline, so synthetic samples are created from training folds only and never leak into validation or test data.

#If a library is missing, run `pip install imbalanced-learn xgboost`.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, RocCurveDisplay, ConfusionMatrixDisplay,
    classification_report, accuracy_score, precision_score, recall_score, f1_score)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from xgboost import XGBClassifier

SEED = 42
sns.set_theme(style="whitegrid")
## 1. Load and clean the data
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(URL)
print(df.shape)
df.head()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
missing = df["TotalCharges"].isna()
print("Null TotalCharges:", missing.sum())
print("Tenure values for those rows:", df.loc[missing, "tenure"].unique())

# These are new customers who have not been billed yet, so 0 is the correct value
df["TotalCharges"] = df["TotalCharges"].fillna(0)
df = df.drop(columns="customerID")
ax = df["Churn"].value_counts().plot.bar(rot=0, figsize=(5, 3.5), title="Class distribution")
ax.bar_label(ax.containers[0])
plt.show()
print(df["Churn"].value_counts(normalize=True).round(3))
## 2. Split and encode
X = df.drop(columns="Churn")
y = (df["Churn"] == "Yes").astype(int)
X["SeniorCitizen"] = X["SeniorCitizen"].map({0: "No", 1: "Yes"})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)

cat_cols = X.select_dtypes(exclude="number").columns.tolist()
prep = ColumnTransformer(
    [("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), cat_cols)],
    remainder="passthrough", verbose_feature_names_out=False)
ratio = (y_train == 0).sum() / (y_train == 1).sum()
print(f"Train {X_train.shape}, test {X_test.shape}, scale_pos_weight = {ratio:.2f}")
## 3. Train with 5-fold cross-validation
def rf(**kw):
    return RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1, **kw)

def xgb(**kw):
    return XGBClassifier(n_estimators=200, subsample=0.8, colsample_bytree=0.8,
                         eval_metric="logloss", random_state=SEED, n_jobs=1, **kw)

rf_grid = {"model__max_depth": [6, 10], "model__min_samples_leaf": [3, 10]}
xgb_grid = {"model__max_depth": [2, 4], "model__learning_rate": [0.02, 0.05]}

configs = {
    "RF + SMOTE": (rf(), True, rf_grid),
    "RF + class weight": (rf(class_weight="balanced"), False, rf_grid),
    "XGB + SMOTE": (xgb(), True, xgb_grid),
    "XGB + scale_pos_weight": (xgb(scale_pos_weight=ratio), False, xgb_grid),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
searches = {}
for name, (model, use_smote, grid) in configs.items():
    steps = [("prep", prep)]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=SEED)))
    steps.append(("model", model))
    searches[name] = GridSearchCV(Pipeline(steps), grid, cv=cv,
                                  scoring="roc_auc", n_jobs=-1).fit(X_train, y_train)
    print(f"{name:25s} CV AUC = {searches[name].best_score_:.4f}  {searches[name].best_params_}")
## 4. Test-set evaluation
#The default threshold of 0.5 is used for the class predictions.
rows, proba, pred = {}, {}, {}
for name, s in searches.items():
    proba[name] = s.predict_proba(X_test)[:, 1]
    pred[name] = s.predict(X_test)
    i = s.best_index_
    rows[name] = {"CV AUC": s.best_score_, "CV AUC std": s.cv_results_["std_test_score"][i],
                  "Test AUC": roc_auc_score(y_test, proba[name]),
                  "Accuracy": accuracy_score(y_test, pred[name]),
                  "Precision": precision_score(y_test, pred[name]),
                  "Recall": recall_score(y_test, pred[name]),
                  "F1": f1_score(y_test, pred[name])}
results = pd.DataFrame(rows).T
print(results.round(3).to_string())

best = results["CV AUC"].idxmax()   # chosen on CV, not on the test set
print("\nSelected model:", best)
print(classification_report(y_test, pred[best], target_names=["Stayed", "Churned"]))
## 5. ROC curves
fig, ax = plt.subplots(figsize=(7, 6))
for name in searches:
    RocCurveDisplay.from_predictions(y_test, proba[name], name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="Chance")
ax.set_title("ROC curves (test set)")
ax.legend(loc="lower right")
plt.show()
## 6. Confusion matrices
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, name in zip(axes.ravel(), searches):
    ConfusionMatrixDisplay.from_predictions(y_test, pred[name], display_labels=["Stayed", "Churned"],
                                            cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(name)
    ax.grid(False)
plt.tight_layout()
plt.show()
## 7. Top 10 feature importances\nShown for the best Random Forest and the best XGBoost (by CV AUC). The two libraries measure importance differently, so compare rankings, not values.
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, prefix in zip(axes, ["RF", "XGB"]):
    name = results[results.index.str.startswith(prefix)]["CV AUC"].idxmax()
    pipe = searches[name].best_estimator_
    imp = pd.Series(pipe["model"].feature_importances_, index=pipe["prep"].get_feature_names_out())
    imp.nlargest(10).iloc[::-1].plot.barh(ax=ax)
    ax.set_title(f"Top 10: {name}")
plt.tight_layout()
plt.show()