"""Quick structural look at the dataset (caches a pickle for faster reloads)."""
import sys
from pathlib import Path
import pandas as pd

xlsx = Path(sys.argv[1])
cache = xlsx.with_suffix(".pkl")
if cache.exists():
    df = pd.read_pickle(cache)
else:
    df = pd.read_excel(xlsx)
    df.to_pickle(cache)

print(df.shape)
print(df.dtypes)
print(df.isna().sum())
print(df["misinformation"].value_counts(dropna=False))
print("unique headlines:", df["news_headline"].nunique(), "unique tweets:", df["related_tweet"].nunique())
print("unique authors:", df["news_author"].nunique())
# Is the label constant per headline?
g = df.dropna(subset=["misinformation"]).groupby("news_headline")["misinformation"].nunique()
print("headlines with >1 label:", (g > 1).sum(), "of", len(g))
a = df.dropna(subset=["misinformation"]).groupby("news_author")["misinformation"].agg(["nunique", "mean", "size"])
print("authors with a single label:", (a["nunique"] == 1).sum(), "of", len(a))
print(a.sort_values("size", ascending=False).head(10))
print("duplicate rows:", df.duplicated().sum())
print(df.describe().T)
