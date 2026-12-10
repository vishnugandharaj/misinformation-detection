"""Stress tests for the original misinformation-detection pipeline.

Usage: python -I scripts/stress_test.py data/Assignment_Data.xlsx
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, train_test_split
from xgboost import XGBClassifier

xlsx = Path(sys.argv[1])
cache = xlsx.with_suffix(".pkl")
raw = pd.read_pickle(cache) if cache.exists() else pd.read_excel(xlsx)

NUM = ["post_replies", "post_retweets", "post_favourites", "post_quotes", "user_followers",
       "user_friends", "user_mentions", "user_favourites", "user_tweets_count", "user_tweet_count_lists"]

print("=" * 70)
print("TEST 0: does the original preprocessing still run on today's pandas?")
print("=" * 70)
d = raw.copy()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    before = d["post_replies"].isna().sum()
    try:
        d["post_replies"].fillna(d["post_replies"].mean(), inplace=True)
    except Exception as e:  # noqa: BLE001
        print("  fillna(inplace=True) raised:", type(e).__name__, e)
    after = d["post_replies"].isna().sum()
    print(f"  NaNs in post_replies before/after original fillna: {before} -> {after}")
    for x in w:
        print("  warning:", x.category.__name__, str(x.message)[:120])
obj_cols = list(d.select_dtypes(include=["object"]).columns)
print("  select_dtypes(include=['object']) finds:", obj_cols or "NOTHING (pandas 3 uses 'str' dtype)")
print("  -> text columns like news_author would survive and XGBoost would crash on them.")

# ---------------------------------------------------------------------------
df = raw.dropna(subset=["news_headline", "related_tweet", "misinformation"]).reset_index(drop=True)
df["text"] = df["news_headline"] + " " + df["related_tweet"]
y = df["misinformation"].astype(int).to_numpy()
groups = df["news_headline"].to_numpy()
num = df[NUM].copy()
num["tweet_engagement"] = num["post_replies"] + num["post_retweets"] + num["post_favourites"]


def xgb():
    return XGBClassifier(eval_metric="logloss", n_jobs=-1, tree_method="hist", random_state=42)


def features(tr, te, text_col="text", use_text=True, use_num=True, max_features=500):
    parts_tr, parts_te = [], []
    if use_text:
        vec = TfidfVectorizer(max_features=max_features)
        parts_tr.append(vec.fit_transform(df.loc[tr, text_col]))
        parts_te.append(vec.transform(df.loc[te, text_col]))
    if use_num:
        parts_tr.append(sp.csr_matrix(num.loc[tr].to_numpy(dtype=float)))
        parts_te.append(sp.csr_matrix(num.loc[te].to_numpy(dtype=float)))
    return sp.hstack(parts_tr).tocsr(), sp.hstack(parts_te).tocsr()


def score(model, Xtr, Xte, tr, te):
    model.fit(Xtr, y[tr])
    p = model.predict_proba(Xte)[:, 1]
    pred = (p >= 0.5).astype(int)
    return accuracy_score(y[te], pred), f1_score(y[te], pred), roc_auc_score(y[te], p)


def report(name, res):
    a, f, r = np.array(res).mean(axis=0) if np.ndim(res) == 2 else res
    print(f"  {name:<58} acc={a:.4f}  f1={f:.4f}  auc={r:.4f}")


idx = np.arange(len(df))
tr, te = train_test_split(idx, test_size=0.3, random_state=42)

print("\n" + "=" * 70)
print("TEST 1: reproduce the original (random 70/30 split, TF-IDF fit on ALL data)")
print("=" * 70)
t = time.time()
vec = TfidfVectorizer(max_features=500).fit(df["text"])  # leak: fit on everything, as in the notebook
T = vec.transform(df["text"])
X_all = sp.hstack([T, sp.csr_matrix(num.to_numpy(dtype=float))]).tocsr()
report("original setup", score(xgb(), X_all[tr], X_all[te], tr, te))
print(f"  ({time.time() - t:.0f}s)")

print("\n" + "=" * 70)
print("TEST 2: fix TF-IDF leakage only (fit on train split)")
print("=" * 70)
report("random split, TF-IDF fit on train", score(xgb(), *features(tr, te), tr, te))

print("\n" + "=" * 70)
print("TEST 3: how much is just memorising headlines? (random split)")
print("=" * 70)
train_rate = pd.Series(y[tr]).groupby(groups[tr]).mean()
p = pd.Series(groups[te]).map(train_rate).fillna(y[tr].mean()).to_numpy()
pred = (p >= 0.5).astype(int)
report("lookup table: headline -> avg label in train (NO model)",
       (accuracy_score(y[te], pred), f1_score(y[te], pred), roc_auc_score(y[te], p)))
print(f"  test rows whose headline also appears in train: {np.isin(groups[te], groups[tr]).mean():.1%}")
report("majority-class baseline", score(DummyClassifier(), *features(tr, te), tr, te))
report("metadata only (no text)", score(xgb(), *features(tr, te, use_text=False), tr, te))
report("tweet text only", score(xgb(), *features(tr, te, text_col="related_tweet", use_num=False), tr, te))
report("headline text only", score(xgb(), *features(tr, te, text_col="news_headline", use_num=False), tr, te))

print("\n" + "=" * 70)
print("TEST 4: honest evaluation - unseen headlines (5-fold GroupKFold by headline)")
print("=" * 70)
gkf = GroupKFold(n_splits=5)
folds = list(gkf.split(idx, y, groups))
for name, kw, mk in [
    ("XGBoost, text+metadata (original features)", {}, xgb),
    ("XGBoost, metadata only", {"use_text": False}, xgb),
    ("XGBoost, tweet text only", {"text_col": "related_tweet", "use_num": False}, xgb),
    ("LogReg, tweet text (5k feats, 1-2 grams)", None, None),
    ("majority class", {}, DummyClassifier),
]:
    res = []
    for ftr, fte in folds:
        if kw is None:
            v = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True, min_df=3)
            Xa = v.fit_transform(df.loc[ftr, "related_tweet"])
            Xb = v.transform(df.loc[fte, "related_tweet"])
            res.append(score(LogisticRegression(max_iter=2000, C=1.0), Xa, Xb, ftr, fte))
        else:
            res.append(score(mk(), *features(ftr, fte, **kw), ftr, fte))
    report(name, res)
    print(f"      per-fold acc: {', '.join(f'{r[0]:.3f}' for r in res)}")

print("\n" + "=" * 70)
print("TEST 5: stability across random seeds (random split, leakage-fixed)")
print("=" * 70)
accs = []
for s in range(5):
    a, b = train_test_split(idx, test_size=0.3, random_state=s)
    accs.append(score(xgb(), *features(a, b), a, b)[0])
print(f"  acc over 5 seeds: mean={np.mean(accs):.4f} std={np.std(accs):.4f}")
