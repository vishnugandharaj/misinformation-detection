"""Data loading, model pipelines and leakage-safe evaluation for misinformation detection."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from xgboost import XGBClassifier

TARGET = "misinformation"
GROUP = "news_headline"
TEXT_COLS = ["news_headline", "related_tweet"]
NUMERIC_COLS = [
    "post_replies", "post_retweets", "post_favourites", "post_quotes", "user_followers",
    "user_friends", "user_mentions", "user_favourites", "user_tweets_count", "user_tweet_count_lists",
]
# Mostly-empty columns (>48% missing) that the original analysis also dropped.
DROPPED_COLS = ["user_following", "user_country"]


def load_data(path: str | Path) -> pd.DataFrame:
    """Load the raw spreadsheet (or a cached .pkl/.parquet) and return a clean frame."""
    path = Path(path)
    if path.suffix == ".pkl":
        df = pd.read_pickle(path)
    elif path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_excel(path)
    return clean(df)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that have no text or no label, and drop the mostly-empty columns.

    Numeric NaNs are left alone: imputation happens inside the model pipeline so it is
    learned from the training fold only.
    """
    df = df.drop(columns=[c for c in DROPPED_COLS if c in df.columns])
    df = df.dropna(subset=[*TEXT_COLS, TARGET]).reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)
    df["tweet_engagement"] = df[["post_replies", "post_retweets", "post_favourites"]].sum(axis=1, min_count=1)
    return df


XGB_PARAMS = dict(tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=42)


def combine_text(d: pd.DataFrame) -> pd.Series:
    return d["news_headline"] + " " + d["related_tweet"]


def _combined_name(transformer, input_features):
    return np.array(["headline_and_tweet"], dtype=object)


def build_model(text: str | None = "combined", text_features: int = 500, use_numeric: bool = True,
                use_author: bool = False, **xgb_overrides) -> Pipeline:
    """TF-IDF text features + engagement/profile counts -> XGBoost.

    The defaults reproduce the feature design that generalised best to unseen headlines
    (see scripts/compare_models.py): one 500-term TF-IDF vocabulary over headline+tweet.
    Larger or separate headline vocabularies let the model memorise story topics and did worse.

    text: "combined" (headline + tweet), "tweet", or None for metadata only.
    Missing numeric values stay NaN; XGBoost learns a default split direction for them.
    use_author adds the fact-checker's name: a strong prior, but it describes the article
    rather than the tweet, so it is off by default.
    """
    transformers = []
    if text == "combined":
        transformers.append(("text", make_pipeline(FunctionTransformer(combine_text, feature_names_out=_combined_name),
                                                   TfidfVectorizer(max_features=text_features)),
                             TEXT_COLS))
    elif text == "tweet":
        transformers.append(("text", TfidfVectorizer(max_features=text_features), "related_tweet"))
    elif text is not None:
        raise ValueError(f"unknown text mode {text!r}")
    if use_numeric:
        transformers.append(("numeric", "passthrough", [*NUMERIC_COLS, "tweet_engagement"]))
    if use_author:
        transformers.append(("author", OneHotEncoder(handle_unknown="ignore", min_frequency=20), ["news_author"]))
    return Pipeline([
        ("features", ColumnTransformer(transformers)),
        ("clf", XGBClassifier(**{**XGB_PARAMS, **xgb_overrides})),
    ])


@dataclass
class CVResult:
    folds: pd.DataFrame
    oof_proba: np.ndarray

    @property
    def summary(self) -> pd.Series:
        return self.folds.agg(["mean", "std"]).T.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1)


def metrics(y_true, proba, threshold: float = 0.5) -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
    }


def grouped_cv(model_factory, df: pd.DataFrame, n_splits: int = 5) -> CVResult:
    """Cross-validate so that every headline lives in exactly one fold.

    A random split leaks: each headline has ~127 tweets, so the test set ends up full of
    headlines the model has already seen labelled.
    """
    X, y, groups = df, df[TARGET].to_numpy(), df[GROUP].to_numpy()
    oof = np.zeros(len(df))
    rows = []
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
        model = model_factory().fit(X.iloc[train_idx], y[train_idx])
        oof[test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]
        rows.append(metrics(y[test_idx], oof[test_idx]))
    return CVResult(pd.DataFrame(rows), oof)
