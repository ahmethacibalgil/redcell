"""Writes bench.csv (100,000 invented rows, or as many as asked for) and times pandas and scikit-learn on it.
Development only: python tools/bench.py [rows]"""
import os, sys, time, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
r = np.random.default_rng(0); n = int((sys.argv + [100_000])[1])
f = pd.DataFrame({"a": r.normal(size=n).round(5), "b": r.exponential(size=n).round(5), "c": r.integers(0, 1000, n), "city": r.choice(["Oba", "Side", "Kemer", "Kas"], n)})
f["label"] = np.where(f.a - f.b + r.normal(size=n) > 0, "yes", "no")
if not os.path.exists("bench.csv") or sum(1 for _ in open("bench.csv", "rb")) != n + 1: f.to_csv("bench.csv", index=False)
def lap(name, work):
    s = time.perf_counter(); x = work(); print(f"{name}: {1000 * (time.perf_counter() - s):.1f} ms"); return x
t = lap("read", lambda: pd.read_csv("bench.csv"))
lap("describe", t.describe)
lap("group", lambda: t.groupby("city").agg(a=("a", "mean"), b=("b", "median")))
lap("sort", lambda: t.sort_values("a"))
lap("repeats", t.drop_duplicates)
lap("value counts", lambda: t.c.value_counts())
side = pd.DataFrame({"c": np.arange(1000.0), "rate": np.arange(1000) * 0.5})
lap("join", lambda: t.merge(side, on="c"))
lap("pivot", lambda: t.pivot_table(index="c", columns="city", values="b", aggfunc="mean"))
lap("melt", lambda: t.melt(["city", "label"]))
lap("correlations", lambda: t.corr(numeric_only=True))
lap("ranked correlations", lambda: t.corr("spearman", numeric_only=True))
lap("write", lambda: t.to_csv())
lap("write binary", lambda: t.to_pickle("bench.pkl"))
lap("read binary", lambda: pd.read_pickle("bench.pkl"))
X = ["a", "b", "c", "city"]
def model(m): return make_pipeline(make_column_transformer((StandardScaler(), X[:3]), (OneHotEncoder(), ["city"])), m)
lap("ridge", lambda: make_pipeline(make_column_transformer((StandardScaler(), ["b", "c"]), (OneHotEncoder(), ["city"])), Ridge()).fit(t[X], t.a))
lap("logistic", lambda: model(LogisticRegression()).fit(t[X], t.label))
s = t.head(10000)
lap("forest, 10000 rows", lambda: model(RandomForestClassifier(100, n_jobs=1)).fit(s[X], s.label))
lap("forest on all cores", lambda: model(RandomForestClassifier(100, n_jobs=-1)).fit(s[X], s.label))
lap("boost, 10000 rows", lambda: model(GradientBoostingClassifier(n_estimators=50, max_depth=3)).fit(s[X], s.label))
lap("binned boost, all cores", lambda: model(HistGradientBoostingClassifier(early_stopping=False)).fit(t[X], t.label))
lap("binned boost for amounts", lambda: make_pipeline(make_column_transformer((StandardScaler(), ["b", "c"]), (OneHotEncoder(), ["city", "label"])), HistGradientBoostingRegressor(early_stopping=False)).fit(t[X[1:] + ["label"]], t.a))
from threadpoolctl import threadpool_limits
with threadpool_limits(1): lap("binned boost, one core", lambda: model(HistGradientBoostingClassifier(early_stopping=False)).fit(t[X], t.label))
fit = model(RandomForestClassifier(100, n_jobs=1)).fit(s[X], s.label)
lap("forest answers", lambda: fit.predict(t[X]))
lap("logistic, 4 classes", lambda: make_pipeline(StandardScaler(), LogisticRegression()).fit(t[["a", "b", "c"]], t.city))
