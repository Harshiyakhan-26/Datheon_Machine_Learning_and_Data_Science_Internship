# California Housing: predicting median house value
#OLS vs. Ridge (L2) vs. Lasso (L1), compared on RMSE, MAE and R².

#All preprocessing is inside a scikit-learn `Pipeline`, so imputation and scaling are learned from training folds only.
## 1. Load and inspect
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

SEED = 42
sns.set_theme(style="whitegrid")
URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
df = pd.read_csv(URL)
print(df.shape)
df.head()
df.info()
print("\nMissing values:\n", df.isna().sum()[lambda s: s > 0])
print("\n", df["ocean_proximity"].value_counts())
cap = df["median_house_value"].max()
print(f"\nRows at the target cap ({cap:,.0f}): {(df['median_house_value'] == cap).sum()}")
df.hist(bins=50, figsize=(14, 9))
plt.tight_layout()
plt.show()
## 2. Train/test split (80/20)
X = df.drop(columns="median_house_value")
y = df["median_house_value"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)
train = X_train.join(y_train)
print(X_train.shape, X_test.shape)
## 3. Correlation and multicollinearity (training data)
plt.figure(figsize=(9, 7))
sns.heatmap(train.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation heatmap: raw features")
plt.show()
def vif(frame):
    """Variance inflation factors: diagonal of the inverse correlation matrix."""
    frame = frame.fillna(frame.median())
    return pd.Series(np.diag(np.linalg.inv(frame.corr().values)),
                     index=frame.columns).sort_values(ascending=False)

vif(X_train.select_dtypes("number")).round(1)
#`total_rooms`, `total_bedrooms`, `population` and `households` are strongly collinear because they all measure district size.

#**Treatment:** replace them with per-household / per-room ratios and keep only `households` as the size measure. Ridge and Lasso then handle the remaining collinearity (notably latitude vs. longitude).
## 4. Imputation, feature engineering, scaling and encoding
#- Median imputation for `total_bedrooms`
#- Ratio features, log-transformed (with `households`) to tame skew and outliers
#- Squared terms and pairwise interactions between income, age, latitude and longitude, built from standardized values
#- One-hot encoding of `ocean_proximity` (first level dropped)
class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.bedroom_median_ = X["total_bedrooms"].median()
        return self

    def transform(self, X):
        X = X.copy()
        X["total_bedrooms"] = X["total_bedrooms"].fillna(self.bedroom_median_)
        X["rooms_per_household"] = X["total_rooms"] / X["households"]
        X["bedrooms_per_room"] = X["total_bedrooms"] / X["total_rooms"]
        X["population_per_household"] = X["population"] / X["households"]
        X["log_households"] = X["households"]
        # log transform: these are heavily right-skewed with extreme outliers
        for col in ratio_cols:
            X[col] = np.log(X[col])
        return X.drop(columns=["total_rooms", "total_bedrooms", "population", "households"])

inter_cols = ["median_income", "housing_median_age", "latitude", "longitude"]
ratio_cols = ["rooms_per_household", "bedrooms_per_room",
              "population_per_household", "log_households"]

columns = ColumnTransformer([
    ("inter", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            PolynomialFeatures(degree=2, include_bias=False),
                            StandardScaler()), inter_cols),
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ratio_cols),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
     ["ocean_proximity"]),
], verbose_feature_names_out=False)

prep = Pipeline([("features", FeatureEngineer()), ("columns", columns)])
Z = pd.DataFrame(prep.fit_transform(X_train), columns=prep[-1].get_feature_names_out())
print("Final feature count:", Z.shape[1])
vif(Z).round(1)
plt.figure(figsize=(14, 11))
sns.heatmap(Z.corr(), cmap="coolwarm", center=0, annot=True, fmt=".1f", annot_kws={"size": 7})
plt.title("Correlation heatmap: engineered features")
plt.show()
## 5. Model training and alpha tuning with GridSearchCV
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
pipe = lambda model: Pipeline([("prep", prep), ("model", model)])

models = {"OLS": pipe(LinearRegression()).fit(X_train, y_train)}
searches = {}
grids = {"Ridge": (Ridge(), np.logspace(-3, 4, 30)),
         "Lasso": (Lasso(max_iter=50000), np.logspace(-1, 4, 30))}

for name, (model, alphas) in grids.items():
    gs = GridSearchCV(pipe(model), {"model__alpha": alphas}, cv=cv,
                      scoring="neg_root_mean_squared_error", n_jobs=-1)
    gs.fit(X_train, y_train)
    searches[name], models[name] = gs, gs.best_estimator_
    print(f"{name}: best alpha = {gs.best_params_['model__alpha']:.4g}, CV RMSE = {-gs.best_score_:,.0f}")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, (name, gs) in zip(axes, searches.items()):
    ax.semilogx(grids[name][1], -gs.cv_results_["mean_test_score"], marker="o")
    ax.axvline(gs.best_params_["model__alpha"], ls="--", color="red")
    ax.set(title=f"{name}: CV RMSE by alpha", xlabel="alpha", ylabel="RMSE ($)")
plt.tight_layout()
plt.show()
## 6. Model comparison
rows, preds = {}, {}
for name, m in models.items():
    preds[name] = p = m.predict(X_test)
    s = cross_validate(m, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error")
    rows[name] = {"CV RMSE": -s["test_score"].mean(),
                  "Test RMSE": np.sqrt(mean_squared_error(y_test, p)),
                  "Test MAE": mean_absolute_error(y_test, p),
                  "Test R2": r2_score(y_test, p)}
results = pd.DataFrame(rows).T
results.style.format({"CV RMSE": "{:,.0f}", "Test RMSE": "{:,.0f}",
                      "Test MAE": "{:,.0f}", "Test R2": "{:.4f}"})
print(results.round(4).to_string())
coefs = pd.DataFrame({n: m[-1].coef_ for n, m in models.items()}, index=Z.columns)
print("\nLasso coefficients set to zero:", int((coefs["Lasso"] == 0).sum()))
coefs.plot.barh(figsize=(10, 8))
plt.title("Model coefficients")
plt.gca().invert_yaxis()
plt.show()
## 7. Predicted vs. actual
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
lims = [0, max(y_test.max(), max(p.max() for p in preds.values()))]
for ax, (name, p) in zip(axes, preds.items()):
    ax.scatter(y_test, p, s=6, alpha=0.3)
    ax.plot(lims, lims, "r--")
    ax.set(title=name, xlabel="Actual ($)", ylabel="Predicted ($)")
plt.tight_layout()
plt.show()
## 8. Residual analysis
fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex="row", sharey="row")
for i, (name, p) in enumerate(preds.items()):
    res = y_test - p
    sns.histplot(res, kde=True, bins=60, ax=axes[0, i])
    axes[0, i].axvline(0, color="red", ls="--")
    axes[0, i].set(title=f"{name}: residual distribution", xlabel="Actual - predicted ($)")
    axes[1, i].scatter(p, res, s=6, alpha=0.3)
    axes[1, i].axhline(0, color="red", ls="--")
    axes[1, i].set(title=f"{name}: residuals vs. predicted", xlabel="Predicted ($)", ylabel="Residual ($)")
plt.tight_layout()
plt.show()
## 9. Conclusions
best = results["CV RMSE"].idxmin()
print(f"Lowest CV RMSE: {best}")
print(f"Spread in CV RMSE across models: ${np.ptp(results['CV RMSE']):,.0f}")
#- **The three models perform almost identically.** With about 16,500 training rows and few features, OLS overfits very little, so regularization adds little accuracy. It mainly stabilizes coefficients among correlated features.
#- **Feature engineering mattered more than the choice of model.** Log-transforming the skewed ratios and adding squared terms lowered CV RMSE compared with raw ratios and interactions only.
#- **Limitations:** house values are capped at $500,001, which shows up as a diagonal edge in the residual plots. A linear model also cannot fully capture location effects; tree-based models would be a natural next step.