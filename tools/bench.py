"""Writes bench.csv (100,000 invented rows) and times pandas and scikit-learn on it. Development only."""
import time, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
r = np.random.default_rng(0); n = 100_000
f = pd.DataFrame({"a": r.normal(size=n).round(5), "b": r.exponential(size=n).round(5), "c": r.integers(0, 1000, n), "city": r.choice(["Oba", "Side", "Kemer", "Kas"], n)})
f["label"] = np.where(f.a - f.b + r.normal(size=n) > 0, "yes", "no")
f.to_csv("bench.csv", index=False)
def lap(name, work):
    s = time.perf_counter(); x = work(); print(f"{name}: {1000 * (time.perf_counter() - s):.0f} ms"); return x
t = lap("read", lambda: pd.read_csv("bench.csv"))
lap("describe", t.describe)
lap("group", lambda: t.groupby("city").agg(a=("a", "mean"), b=("b", "median")))
lap("sort", lambda: t.sort_values("a"))
lap("repeats", t.drop_duplicates)
X = ["a", "b", "c", "city"]
def model(m): return make_pipeline(make_column_transformer((StandardScaler(), X[:3]), (OneHotEncoder(), ["city"])), m)
lap("logistic", lambda: model(LogisticRegression()).fit(t[X], t.label))
s = t.head(10000)
lap("forest, 10000 rows", lambda: model(RandomForestClassifier(100, n_jobs=1)).fit(s[X], s.label))
lap("forest on all cores", lambda: model(RandomForestClassifier(100, n_jobs=-1)).fit(s[X], s.label))
