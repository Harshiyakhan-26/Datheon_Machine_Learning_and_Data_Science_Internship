# Sentiment Analysis of Reviews
#TF-IDF features with Multinomial Naive Bayes and Logistic Regression.

#**Note on data:** the provided `sentiment_reviews.csv` contains only 10 rows, too few to train or benchmark a model. Training and benchmarking therefore use the **NLTK `movie_reviews` corpus** (2,000 balanced reviews). The provided file is used as a small cross-domain test (movie → product reviews).
## 1. Setup
import re, html
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
for pkg in ["movie_reviews", "stopwords", "wordnet"]:
    nltk.download(pkg, quiet=True)
from nltk.corpus import movie_reviews, stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix)
SEED = 42
## 2. Load the data
data = pd.DataFrame(
    [(movie_reviews.raw(f), label)
     for label in ["neg", "pos"] for f in movie_reviews.fileids(label)],
    columns=["review_text", "sentiment"])
data["sentiment"] = data["sentiment"].map({"neg": "negative", "pos": "positive"})
print(data.shape)
print(data["sentiment"].value_counts())
data.head()
URL = "https://www.datheon.in/datasets/sentiment_reviews.csv"
try:
    product = pd.read_csv(URL)
    print("Loaded from URL")
except Exception:
    # Offline fallback: a copy of the file's 10 rows
    from io import StringIO
    product = pd.read_csv(StringIO("""review_id,review_text,sentiment
1,"The product quality is exceptional, exceeded all my expectations!",positive
2,"Terrible customer service and the item arrived completely damaged.",negative
3,"Average performance, decent for the price point but nothing special.",neutral
4,"Absolutely love this! Easy to setup, robust, and works flawlessly.",positive
5,"Stopped working after two days. Extremely disappointed with the purchase.",negative
6,"Customer support helped resolve my setup question within ten minutes.",positive
7,"Delivery was slow and package was missing one adapter cable.",negative
8,"Clean interface and intuitive controls. Highly recommended for students.",positive
9,"Not worth the money, plenty of better alternatives available.",negative
10,"Great value and durable build. Would definitely purchase again.",positive
"""))
    print("URL unreachable; using the embedded copy")
product
## 3. Text preprocessing\nNegation words such as *not* and *never* are kept, because removing them can flip a review's meaning.
NEGATIONS = {"no", "not", "nor", "never"}
STOPWORDS = set(stopwords.words("english")) - NEGATIONS
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = html.unescape(str(text)).lower()
    text = re.sub(r"<[^>]+>", " ", text)                 # HTML tags
    text = re.sub(r"n\s?['’]\s?t\b", " not", text)        # isn't -> is not
    tokens = re.findall(r"[a-z]+", text)                 # drops punctuation and digits
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return " ".join(lemmatizer.lemmatize(lemmatizer.lemmatize(t, "v"), "n") for t in tokens)

sample = "<br/>The movies weren't amazing; I've never been so bored!"
print(clean_text(sample))
data["clean"] = data["review_text"].apply(clean_text)
## 4. Split and vectorize\n80/20 stratified split. TF-IDF is fitted on the training reviews only.
X_train, X_test, y_train, y_test = train_test_split(
    data["clean"], data["sentiment"], test_size=0.20, stratify=data["sentiment"], random_state=SEED)

def vectorizer():
    return TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)

tfidf = vectorizer()
A = tfidf.fit_transform(X_train)
B = tfidf.transform(X_test)
print(A.shape, B.shape)
## 5. Train and benchmark
models = {"Multinomial NB": MultinomialNB(),
          "Logistic Regression": LogisticRegression(max_iter=1000)}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows, preds = {}, {}
for name, model in models.items():
    preds[name] = p = model.fit(A, y_train).predict(B)
    s = cross_val_score(make_pipeline(vectorizer(), model), X_train, y_train, cv=cv)
    rows[name] = {"CV accuracy": s.mean(), "Test accuracy": accuracy_score(y_test, p),
                  "Precision": precision_score(y_test, p, average="macro"),
                  "Recall": recall_score(y_test, p, average="macro"),
                  "F1": f1_score(y_test, p, average="macro")}
results = pd.DataFrame(rows).T
print(results.round(3).to_string())
for name, p in preds.items():
    print(f"\n===== {name} =====")
    print(classification_report(y_test, p, digits=3))
labels = ["negative", "positive"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (name, p) in zip(axes, preds.items()):
    sns.heatmap(confusion_matrix(y_test, p, labels=labels), annot=True, fmt="d", cmap="Blues",
                cbar=False, xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set(title=name, xlabel="Predicted", ylabel="Actual")
plt.tight_layout()
plt.show()
### Most influential terms (Logistic Regression)
coef = pd.Series(models["Logistic Regression"].coef_[0], index=tfidf.get_feature_names_out())
pd.concat([coef.nsmallest(12), coef.nlargest(12).iloc[::-1]]).plot.barh(figsize=(8, 7))
plt.title("Negative (left) and positive (right) terms")
plt.show()
## 6. Cross-domain test on the provided product reviews\nThe neutral row is excluded, since the task is binary.
ext = product[product["sentiment"] != "neutral"].copy()
E = tfidf.transform(ext["review_text"].apply(clean_text))
for name, model in models.items():
    ext[name] = model.predict(E)
    print(f"{name}: {(ext[name] == ext['sentiment']).sum()}/{len(ext)} correct")
ext[["review_text", "sentiment", *models]]
## 7. `predict_sentiment()` helper\nProbabilities close to 50% are reported as uncertain.
def predict_sentiment(text, model_name="Logistic Regression", margin=0.05):
    model = models[model_name]
    features = tfidf.transform([clean_text(text)])
    if features.nnz == 0:
        return "unknown (no recognized words)", None
    probs = model.predict_proba(features)[0]
    i = probs.argmax()
    label = model.classes_[i] if probs[i] >= 0.5 + margin else "uncertain"
    return label, round(float(probs[i]), 3)

for phrase in ["A brilliant, moving film with wonderful performances",
               "Boring plot and terrible acting, a complete waste of time",
               "This was not good at all",
               "Stopped working after two days"]:
    print(f"{phrase!r} -> {predict_sentiment(phrase)}")
def interactive_test():
    while True:
        text = input("Enter a review (blank to quit): ").strip()
        if not text:
            break
        print(predict_sentiment(text))

# Uncomment to try your own phrases:
# interactive_test()