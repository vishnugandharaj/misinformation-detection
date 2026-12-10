"""Generate notebooks/misinformation_detection.ipynb from code (keeps the notebook reviewable).

Usage: python scripts/build_notebook.py   (then execute it with nbconvert)
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Detecting misinformation in tweets about fact-checked news

Each row is a tweet that references a fact-checked news headline, along with engagement counts and
profile details of the account that posted it. The task is to predict whether the tweet spreads
misinformation.

**Key finding:** the dataset has ~134k tweets but only ~1,058 distinct headlines. A random train/test
split puts the *same headlines* in train and test, so a model can score ~94% just by recognising the
story. Evaluated honestly, on headlines it has never seen, the original model scores ~77%. This notebook
shows the trap, then builds and evaluates a model the honest way."""),
    code("""import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, str(Path.cwd().parent / "src"))
from misinfo import build_model, grouped_cv, load_data, metrics
from misinfo.pipeline import NUMERIC_COLS, TARGET

sns.set_theme(style="whitegrid")
DATA = Path("../data/Assignment_Data.xlsx")
df = load_data(DATA)
print(df.shape)"""),
    md("## 1. Exploration"),
    code("""fig, axes = plt.subplots(1, 3, figsize=(16, 4))
df[TARGET].map({0: "legitimate", 1: "misinformation"}).value_counts().plot.bar(ax=axes[0], rot=0, color=["#4C72B0", "#DD8452"])
axes[0].set_title("Class balance")

per_headline = df.groupby("news_headline").agg(n=(TARGET, "size"), rate=(TARGET, "mean"))
per_headline["n"].clip(upper=1000).plot.hist(bins=50, ax=axes[1], log=True)
axes[1].set_title(f"Tweets per headline ({len(per_headline):,} headlines)")
axes[1].set_xlabel("tweets (clipped at 1000)")

per_headline["rate"].plot.hist(bins=20, ax=axes[2])
axes[2].set_title("Share of misinformation tweets per headline")
plt.tight_layout(); plt.show()

print(f"Headlines whose tweets are >90% one label: {((per_headline.rate < .1) | (per_headline.rate > .9)).mean():.0%}")"""),
    md("""Most headlines are almost entirely one label. That's why knowing the headline gives away most of the
answer, and why the headline must not appear on both sides of a train/test split."""),
    code("""num = df[NUMERIC_COLS + ["tweet_engagement"]]
plt.figure(figsize=(10, 7))
sns.heatmap(np.log1p(num).corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation of log-scaled numeric features"); plt.show()"""),
    md("""## 2. The leakage trap: the original evaluation

Here I reproduce the original approach (500 TF-IDF features + metadata → XGBoost, random 70/30 split)
and compare it with a lookup table that uses **no model at all**: it predicts each headline's average
label from the training rows."""),
    code("""idx = np.arange(len(df)); y = df[TARGET].to_numpy()
tr, te = train_test_split(idx, test_size=0.3, random_state=42)

vec = TfidfVectorizer(max_features=500)
text = df["news_headline"] + " " + df["related_tweet"]
X = lambda rows, fit=False: sp.hstack([(vec.fit_transform if fit else vec.transform)(text.iloc[rows]),
                                       sp.csr_matrix(df.iloc[rows][NUMERIC_COLS].to_numpy(float))]).tocsr()
Xtr = X(tr, fit=True); Xte = X(te)
xgb = XGBClassifier(eval_metric="logloss", tree_method="hist", random_state=42).fit(Xtr, y[tr])
original = metrics(y[te], xgb.predict_proba(Xte)[:, 1])

lookup = pd.Series(y[tr]).groupby(df["news_headline"].to_numpy()[tr]).mean()
p_lookup = df["news_headline"].iloc[te].map(lookup).fillna(y[tr].mean()).to_numpy()
memorise = metrics(y[te], p_lookup)

print(f"Test rows whose headline is also in train: {df.news_headline.iloc[te].isin(df.news_headline.iloc[tr]).mean():.0%}")
pd.DataFrame({"original XGBoost (random split)": original, "headline lookup table, no ML": memorise}).T.round(3)"""),
    md("""The lookup table matches or beats the model, so the 94% mostly measures memorised headlines rather
than learned signal. A realistic test asks: *for a story we haven't seen before, can we tell which tweets
are misinformation?* From here on, evaluation uses **GroupKFold by headline**, so every headline is in
exactly one fold."""),
    md("## 3. Honest evaluation: grouped 5-fold cross-validation"),
    code("""from sklearn.dummy import DummyClassifier

results = {
    "XGBoost: headline+tweet TF-IDF + counts (final)": grouped_cv(build_model, df),
    "XGBoost: tweet text only": grouped_cv(lambda: build_model(text="tweet", use_numeric=False), df),
    "XGBoost: counts only, no text": grouped_cv(lambda: build_model(text=None), df),
    "majority class": grouped_cv(lambda: build_model(text=None).set_params(clf=DummyClassifier()), df),
}
pd.DataFrame({k: v.summary for k, v in results.items()}).T"""),
    md("""**The final model** (`src/misinfo/pipeline.py`) keeps the original feature design (one 500-term TF-IDF
vocabulary over headline + tweet, plus engagement/profile counts, fed to XGBoost). Now every step sits
inside a scikit-learn `Pipeline`, so it's fitted only on training folds, and evaluation holds out whole
headlines.

**What I tried that didn't help** (`scripts/compare_models.py`, same grouped CV):

| Variant | Accuracy | ROC AUC |
|---|---|---|
| **final: 500-term TF-IDF over headline + tweet** | **0.754–0.765 ± 0.05** | **0.845–0.856** |
| 5k tweet 1–2-grams, no headline, log counts, 400 regularised trees | 0.755 ± 0.040 | 0.843 |
| + separate 300-term headline vocabulary, depth 4 | 0.710 ± 0.080 | 0.787 |
| + separate 2k-term headline vocabulary | 0.734 ± 0.032 | 0.813 |

The final model's range covers this notebook's run and a separate comparison run. Fold-to-fold spread is
about ±0.05, so differences under ~0.03 are noise. The tweet-only variant ties the final model at roughly
10× the training cost. Separate headline vocabularies are clearly worse: they let the trees memorise story
topics, which is exactly what fails on new stories. More capacity didn't buy generalisation.

`build_model(use_author=True)` also adds the fact-checker's name. It's a strong prior (some fact-checkers
mostly cover false claims), but it describes the article rather than the tweet, so it isn't used."""),
    md("## 4. Errors and threshold"),
    code("""best = results["XGBoost: headline+tweet TF-IDF + counts (final)"]
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
RocCurveDisplay.from_predictions(y, best.oof_proba, ax=axes[0], name="final model")
RocCurveDisplay.from_predictions(y, results["XGBoost: tweet text only"].oof_proba, ax=axes[0], name="tweet text only")
axes[0].plot([0, 1], [0, 1], "k--", lw=1); axes[0].set_title("ROC on unseen headlines")
ConfusionMatrixDisplay.from_predictions(y, (best.oof_proba >= .5).astype(int), ax=axes[1],
                                        display_labels=["legit", "misinfo"], cmap="Blues", values_format=",")
axes[1].set_title("Confusion matrix (threshold 0.5)")
plt.tight_layout(); plt.show()"""),
    code("""per_story = (df.assign(correct=((best.oof_proba >= .5).astype(int) == y))
             .groupby("news_headline").agg(tweets=("correct", "size"), accuracy=("correct", "mean")))
print("Accuracy across headlines (weighted equally):")
print(per_story["accuracy"].describe().round(3).to_string())
per_story["accuracy"].plot.hist(bins=20, figsize=(7, 3.5), title="Accuracy per headline (each bar = number of stories)")
plt.xlabel("accuracy on that story's tweets"); plt.show()"""),
    md("## 5. What the model looks at"),
    code("""final = build_model().fit(df, y)
names = final.named_steps["features"].get_feature_names_out()
gain = final.named_steps["clf"].get_booster().get_score(importance_type="gain")
imp = pd.Series({names[int(k[1:])]: v for k, v in gain.items()}).sort_values()
top = imp.tail(25)
plt.figure(figsize=(8, 9))
top.plot.barh(color=["#4C72B0" if n.startswith("text__") else "#55A868" for n in top.index])
plt.title("Top 25 features by XGBoost gain\\n(blue = words from headline+tweet, green = counts)")
plt.tight_layout(); plt.show()
imp.groupby(imp.index.str.split("__").str[0]).sum().div(imp.sum()).round(3).rename("share of total gain")"""),
    md("""## 6. Limitations and next steps

- **Topic shift:** performance varies a lot between folds because some stories are much harder than others. Accuracy on a new story depends on how similar it is to stories already seen.
- **Labels:** the label is per tweet, but most headlines are nearly single-label, so the model partly learns which *kinds* of story are false.
- **Next steps:** a transformer encoder (e.g. a sentence-embedding model) for the tweet text, modelling the tweet *relative to* its headline (stance: agrees or debunks?), and probability calibration and threshold choice for the use case (flagging for human review favours recall).
- **Original version:** the original course notebook is kept in [`original/`](../original/) for comparison."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = ROOT / "notebooks" / "misinformation_detection.ipynb"
nbf.write(nb, out)
print("wrote", out)
