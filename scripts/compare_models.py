"""Compare XGBoost feature variants under headline-grouped 5-fold CV.

Usage: python scripts/compare_models.py data/Assignment_Data.xlsx

Result on the course dataset (accuracy / ROC AUC, mean ± std over 5 folds):
    final: 500-term TF-IDF over headline+tweet      0.765 ± 0.041 / 0.856
    tweet 5k words, no headline                     0.755 ± 0.040 / 0.843
    tweet 5k + headline 300, depth 4                0.710 ± 0.080 / 0.787
    tweet 5k + headline 300, depth 4, mcw 50        0.719 ± 0.066 / 0.798
    tweet 5k + headline 2k, 400 trees (notebook v1) 0.734 ± 0.032 / 0.813
Bigger / separate headline vocabularies let the model memorise story topics and generalise worse.
"""
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

import numpy as np  # noqa: E402
from misinfo import build_model, grouped_cv, load_data  # noqa: E402
from misinfo.pipeline import NUMERIC_COLS, XGB_PARAMS  # noqa: E402


def separate_vocab(tweet_features=5000, headline_features=0, **xgb):
    """Separate 1-2-gram TF-IDF for tweet and headline + log counts."""
    tf = dict(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode")
    parts = [("tweet", TfidfVectorizer(min_df=5, max_features=tweet_features, **tf), "related_tweet"),
             ("numeric", FunctionTransformer(np.log1p), [*NUMERIC_COLS, "tweet_engagement"])]
    if headline_features:
        parts.append(("headline", TfidfVectorizer(min_df=2, max_features=headline_features, **tf),
                      "news_headline"))
    params = {**XGB_PARAMS, "n_estimators": 400, "learning_rate": 0.1, "subsample": 0.8,
              "colsample_bytree": 0.5, "min_child_weight": 5, **xgb}
    return Pipeline([("f", ColumnTransformer(parts)), ("clf", XGBClassifier(**params))])


VARIANTS = {
    "final: 500-term TF-IDF over headline+tweet": build_model,
    "tweet 5k words, no headline": separate_vocab,
    "tweet 5k + headline 300, depth 4": partial(separate_vocab, headline_features=300, max_depth=4),
    "tweet 5k + headline 300, depth 4, mcw 50": partial(separate_vocab, headline_features=300, max_depth=4,
                                                        min_child_weight=50),
    "tweet 5k + headline 2k (notebook v1)": partial(separate_vocab, headline_features=2000),
}

if __name__ == "__main__":
    df = load_data(sys.argv[1])
    rows = {}
    for name, factory in VARIANTS.items():
        t = time.time()
        res = grouped_cv(factory, df)
        rows[name] = res.summary
        print(f"{name} ({time.time() - t:.0f}s) acc per fold: {res.folds['accuracy'].round(3).tolist()}", flush=True)
    print(pd.DataFrame(rows).T.to_string(), flush=True)
