"""Fast tests on synthetic data - no real dataset needed, so they run in CI."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from misinfo import build_model, clean, grouped_cv, metrics  # noqa: E402
from misinfo.pipeline import NUMERIC_COLS, TARGET  # noqa: E402


@pytest.fixture
def toy() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n, n_headlines = 400, 40
    h = rng.integers(0, n_headlines, n)
    label = (h % 2).astype(float)
    words = np.where(label == 1, "hoax fake claim", "verified report official")
    df = pd.DataFrame({
        "news_author": rng.choice(["A", "B", "C"], n),
        "news_headline": [f"headline number {i}" for i in h],
        "related_tweet": [f"{w} tweet {i}" for i, w in enumerate(words)],
        **{c: rng.integers(0, 1000, n).astype(float) for c in NUMERIC_COLS},
        "user_following": np.nan,
        "user_country": None,
        TARGET: label,
    })
    df.loc[0, "post_replies"] = np.nan          # numeric gap -> imputed in pipeline
    df.loc[1, "related_tweet"] = None           # missing text -> row dropped
    df.loc[2, TARGET] = np.nan                  # missing label -> row dropped
    return df


def test_clean_drops_bad_rows_and_columns(toy):
    out = clean(toy)
    assert len(out) == len(toy) - 2
    assert "user_following" not in out and "user_country" not in out
    assert out[TARGET].dtype.kind == "i"
    assert "tweet_engagement" in out


def test_clean_does_not_mutate_input(toy):
    before = toy.copy()
    clean(toy)
    pd.testing.assert_frame_equal(toy, before)


@pytest.mark.parametrize("kwargs", [{}, {"use_author": True}, {"text": "tweet"}, {"text": None}])
def test_model_fits_and_predicts_probabilities(toy, kwargs):
    df = clean(toy)
    model = build_model(**kwargs).fit(df, df[TARGET])
    p = model.predict_proba(df)[:, 1]
    assert p.shape == (len(df),) and ((p >= 0) & (p <= 1)).all()


def test_model_handles_unseen_author_and_nan(toy):
    df = clean(toy)
    model = build_model(use_author=True).fit(df, df[TARGET])
    new = df.head(3).copy()
    new["news_author"] = "Someone New"
    new["user_followers"] = np.nan
    assert model.predict_proba(new).shape == (3, 2)


def test_grouped_cv_never_shares_headlines(toy, monkeypatch):
    from sklearn.model_selection import GroupKFold

    df = clean(toy)
    for tr, te in GroupKFold(5).split(df, groups=df["news_headline"]):
        assert not set(df.iloc[tr]["news_headline"]) & set(df.iloc[te]["news_headline"])
    res = grouped_cv(build_model, df)
    assert len(res.folds) == 5 and res.oof_proba.shape == (len(df),)


def test_feature_names_available(toy):
    df = clean(toy)
    names = build_model().fit(df, df[TARGET])[:-1].get_feature_names_out()
    assert any(n.startswith("text__") for n in names) and "numeric__user_followers" in names


def test_unknown_text_mode_rejected():
    with pytest.raises(ValueError):
        build_model(text="headline-only")


def test_metrics_perfect_prediction():
    m = metrics(np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.8, 0.2]))
    assert m["accuracy"] == m["f1"] == m["roc_auc"] == 1.0
