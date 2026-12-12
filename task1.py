# Iris Species Classification
#Logistic Regression vs. Decision Tree, with an 80/20 split and `StandardScaler`.

#Steps:** load data → explore → split → scale → train → evaluate → visualize
## 1. Setup and data loading
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix)

SEED = 42
sns.set_theme(style="whitegrid")

URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
df = pd.read_csv(URL)
df.head()
print("Shape:", df.shape)
print("Missing values:", df.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print(df["species"].value_counts())
df.describe()
#The classes are balanced (50 each). The duplicated row is kept: two flowers can have identical measurements.

## 2. Exploratory pairplot
sns.pairplot(df, hue="species", diag_kind="kde")
plt.suptitle("Iris pairwise feature relationships", y=1.02)
plt.show()


#*Setosa* separates cleanly on the petal features. *Versicolor* and *virginica* overlap, so most errors should occur between those two.
## 3. Train/test split and scaling
#The split is stratified to keep class proportions equal. The scaler is fitted on the **training set only**, which avoids leaking test information into training.
X = df.drop(columns="species")
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
print("Train:", X_train_s.shape, " Test:", X_test_s.shape)


## 4. Model training
#Decision trees don't need scaling, but both models get the same input for consistency. The tree depth is capped at 3 to limit overfitting.
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
    "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=SEED),
}
preds = {name: m.fit(X_train_s, y_train).predict(X_test_s) for name, m in models.items()}


## 5. Evaluation
### Classification reports
for name, p in preds.items():
    print(f"===== {name} =====")
    print(classification_report(y_test, p, digits=3))

### Benchmark table (macro-averaged)
results = pd.DataFrame({
    name: {
        "Accuracy": accuracy_score(y_test, p),
        "Precision": precision_score(y_test, p, average="macro"),
        "Recall": recall_score(y_test, p, average="macro"),
        "F1-score": f1_score(y_test, p, average="macro"),
    } for name, p in preds.items()}).T
results.round(3)
ax = results.plot.bar(figsize=(8, 4), rot=0)
ax.set_ylim(0, 1.1)
ax.set_title("Test-set performance")
ax.legend(loc="lower center", ncol=4)
plt.show()

### Confusion matrix heatmaps
labels = models["Logistic Regression"].classes_
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, (name, p) in zip(axes, preds.items()):
    sns.heatmap(confusion_matrix(y_test, p, labels=labels), annot=True, fmt="d",
                cmap="Blues", cbar=False, xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set(title=name, xlabel="Predicted", ylabel="Actual")
plt.tight_layout()
plt.show()


## 6. Decision boundaries
#A boundary plot can only show two dimensions, so these models are **retrained on petal length and petal width only**. Their scores differ from the four-feature models above.
feats = ["petal_length", "petal_width"]
sc2 = StandardScaler()
A = sc2.fit_transform(X_train[feats])
B = sc2.transform(X_test[feats])
codes = {c: i for i, c in enumerate(labels)}
colors = ["#4C72B0", "#DD8452", "#55A868"]

xx, yy = np.meshgrid(np.linspace(A[:, 0].min()-0.5, A[:, 0].max()+0.5, 400),
                     np.linspace(A[:, 1].min()-0.5, A[:, 1].max()+0.5, 400))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (name, base) in zip(axes, models.items()):
    m = type(base)(**base.get_params()).fit(A, y_train)
    Z = pd.Series(m.predict(np.c_[xx.ravel(), yy.ravel()])).map(codes).to_numpy().reshape(xx.shape)
    ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5, 2.5], colors=colors, alpha=0.25)
    for c, color in zip(labels, colors):
        tr, te = (y_train == c).to_numpy(), (y_test == c).to_numpy()
        ax.scatter(*A[tr].T, color=color, label=c, s=30)
        ax.scatter(*B[te].T, color=color, marker="*", s=130, edgecolor="black")
    ax.set(title=f"{name} (2-feature test acc: {m.score(B, y_test):.3f})",
           xlabel="petal length (scaled)", ylabel="petal width (scaled)")
    ax.legend(title="circles: train, stars: test")
plt.tight_layout()
plt.show()


## 7. Extra checks: tree structure and cross-validation
#The test set has only 30 samples, so one error changes accuracy by about 3.3 points. 5-fold cross-validation gives a steadier comparison.
plt.figure(figsize=(12, 6))
plot_tree(models["Decision Tree"], feature_names=list(X.columns), class_names=list(labels),
          filled=True, rounded=True, fontsize=9)
plt.title("Decision tree (thresholds are in standardized units)")
plt.show()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
for name, m in models.items():
    s = cross_val_score(make_pipeline(StandardScaler(), m), X, y, cv=cv)
    print(f"{name:20s} CV accuracy: {s.mean():.3f} ± {s.std():.3f}")