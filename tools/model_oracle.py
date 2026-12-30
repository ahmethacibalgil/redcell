"""Prints core/model_oracle_tests.blood: the answers of scikit-learn on small tables. Development only."""
import math
import numpy as np, pandas as pd, sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, QuantileRegressor, Ridge, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import *

def lit(x):
    r = repr(float(x)); return "std.f64.NAN" if r == "nan" else r
def arr(xs): return "[" + ", ".join(lit(x) for x in np.asarray(xs).ravel()) + "]"

iris = load_iris(as_frame=True)
f = iris.data.copy(); f.columns = ["sl", "sw", "pl", "pw"]
f["kind"] = [iris.target_names[k] for k in iris.target]
rng = np.random.default_rng(5)
f = f.iloc[rng.permutation(150)].reset_index(drop=True)
m = 90
house = pd.DataFrame({"area": rng.normal(100, 30, m).round(3), "age": rng.uniform(0, 40, m).round(3), "city": rng.choice(["Alanya", "Kemer", "Side"], m)})
house["price"] = (house.area * 21.7 - house.age * 13 + house.city.map({"Alanya": 400, "Kemer": 100, "Side": 0}) + rng.normal(0, 90, m)).round(3)
house.loc[rng.choice(m, 6, replace=False), "age"] = np.nan
out = [f"/// Written by tools/model_oracle.py from the answers of scikit-learn {sklearn.__version__}. Do not edit.", "namespace redcell", "",
  'priv const IRIS: str = r#"' + f.to_csv(index=False) + '"#', "", 'priv const HOUSES: str = r#"' + house.to_csv(index=False) + '"#', "",
  "priv fn near_to(got: [f64], want: [f64], slack: f64) -> bool {", "    if got.len() != want.len() { return false }",
  "    for i in 0..got.len() { if !(std.f64.abs(got[i] - want[i]) <= slack * std.f64.max(1.0, std.f64.abs(want[i]))) { return false } }", "    true", "}", "",
  "/// Every third row is for testing.",
  "priv fn halves(text: str) -> (Table, Table) fails { Error } {", "    let t = parse_csv(std.bytes.of_str(text), CsvReader {})?",
  "    (t.take([r for r in 0..t.rows() if r % 3 != 0])?, t.take([r for r in 0..t.rows() if r % 3 == 0])?)", "}", ""]
def halves(t): i = np.arange(len(t)); return t[i % 3 != 0], t[i % 3 == 0]
def test(name, body): out.extend([f'test "scikit-learn agrees: {name}" {{'] + ["    " + b for b in body] + ["}", ""])
X = ["sl", "sw", "pl", "pw"]
a, b = halves(f)
def lr(): return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, tol=1e-12, max_iter=100000, solver="newton-cg"))
q = lr().fit(a[X], a.kind)
test("logistic regression with three classes", ["let (a, b) = halves(IRIS)?", 'let m = train(a, Training { target: "kind", learner: .Logistic { alpha: 1.0 } })?', 'assert m.classes() == ["setosa", "versicolor", "virginica"]', f"assert near_to(m.raw(b)?.data, {arr(q.predict_proba(b[X]))}, 1e-6)"])
a2, b2 = a[a.kind != "setosa"], b[b.kind != "setosa"]
q2 = lr().fit(a2[X], a2.kind)
test("logistic regression with two classes", ["let (a, b) = halves(IRIS)?", 'let a2 = a.filter { r => r.text("kind")? != "setosa" }?', 'let b2 = b.filter { r => r.text("kind")? != "setosa" }?', 'let m = train(a2, Training { target: "kind", learner: .Logistic { alpha: 1.0 } })?', f'assert near_to(m.chances(b2, "virginica")?, {arr(q2.predict_proba(b2[X])[:, 1])}, 1e-6)'])
kn = make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(a[X], a.kind)
test("nearest neighbours", ["let (a, b) = halves(IRIS)?", 'let m = train(a, Training { target: "kind", learner: .Neighbors { count: 5 } })?', f"assert near_to(m.raw(b)?.data, {arr(kn.predict_proba(b[X]))}, 1e-12)"])
p = q.predict(b[X]); names = list(iris.target_names)
pr, rc, f1, su = precision_recall_fscore_support(b.kind, p, labels=names)
test("confusion matrix and scores", ["let (a, b) = halves(IRIS)?", 'let m = train(a, Training { target: "kind", learner: .Logistic { alpha: 1.0 } })?', 'let c = confusion(b.data("kind")?, m.predict(b)?)?', f"assert c.counts == {confusion_matrix(b.kind, p, labels=names).ravel().tolist()}", "let s = c.scores()?", f'assert near_to(s.numbers("precision")?, {arr(pr)}, 1e-12)', f'assert near_to(s.numbers("recall")?, {arr(rc)}, 1e-12)', f'assert near_to(s.numbers("f1")?, {arr(f1)}, 1e-12)', f"assert near_to([c.accuracy()], {arr([accuracy_score(b.kind, p)])}, 1e-12)"])
H = ["area", "age", "city"]; ha, hb = halves(house)
def prep(): return make_column_transformer((make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["area", "age"]), (OneHotEncoder(), ["city"]))
for name, model, code in [("ridge regression", Ridge(1.0), ".Line { alpha: 1.0 }"), ("nearest neighbours for amounts", KNeighborsRegressor(5), ".Neighbors { count: 5 }")]:
    r = make_pipeline(prep(), model).fit(ha[H], ha.price); g = r.predict(hb[H])
    test(name, ["let (a, b) = halves(HOUSES)?", f'let m = train(a, Training {{ target: "price", learner: {code} }})?', f"assert near_to(m.raw(b)?.data, {arr(g)}, 1e-9)", 'let e = errors(b.numbers("price")?, m.raw(b)?.data)?', f"assert near_to([e.mean, e.root, e.explained], {arr([mean_absolute_error(hb.price, g), math.sqrt(mean_squared_error(hb.price, g)), r2_score(hb.price, g)])}, 1e-9)"])
tr = DecisionTreeRegressor(max_depth=3, min_samples_leaf=4, random_state=0).fit(ha[["area"]], ha.price)
test("regression tree", ["let (a, b) = halves(HOUSES)?", 'let m = train(a, Training { target: "price", learner: .Tree { depth: 3, leaf: 4 }, features: ["area"] })?', f'assert near_to(m.raw(b)?.data, {arr(tr.predict(hb[["area"]]))}, 1e-9)'])
tc = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=0).fit(a[["pl"]], a.kind)
test("classification tree", ["let (a, b) = halves(IRIS)?", 'let m = train(a, Training { target: "kind", learner: .Tree { depth: 3, leaf: 5 }, features: ["pl"] })?', f'assert near_to(m.raw(b)?.data, {arr(tc.predict_proba(b[["pl"]]))}, 1e-9)'])
# One feature at a time, as scikit-learn breaks ties between features by chance.
gb = GradientBoostingRegressor(n_estimators=30, max_depth=3, min_samples_leaf=4, random_state=0).fit(ha[["area"]], ha.price)
test("boosted trees for amounts", ["let (a, b) = halves(HOUSES)?", 'let m = train(a, Training { target: "price", learner: .Boost { rounds: 30, leaf: 4 }, features: ["area"] })?', f'assert near_to(m.raw(b)?.data, {arr(gb.predict(hb[["area"]]))}, 1e-8)'])
g2 = GradientBoostingClassifier(n_estimators=20, max_depth=2, min_samples_leaf=5, random_state=0).fit(a2[["pl"]], a2.kind)
test("boosted trees with two classes", ["let (a, b) = halves(IRIS)?", 'let a2 = a.filter { r => r.text("kind")? != "setosa" }?', 'let b2 = b.filter { r => r.text("kind")? != "setosa" }?', 'let m = train(a2, Training { target: "kind", learner: .Boost { rounds: 20, depth: 2, leaf: 5 }, features: ["pl"] })?', f'assert near_to(m.raw(b2)?.data, {arr(g2.predict_proba(b2[["pl"]]))}, 1e-8)'])
g3 = GradientBoostingClassifier(n_estimators=20, max_depth=2, min_samples_leaf=5, random_state=0).fit(a[["pl"]], a.kind)
test("boosted trees with three classes", ["let (a, b) = halves(IRIS)?", 'let m = train(a, Training { target: "kind", learner: .Boost { rounds: 20, depth: 2, leaf: 5 }, features: ["pl"] })?', f'assert near_to(m.raw(b)?.data, {arr(g3.predict_proba(b[["pl"]]))}, 1e-8)'])
# Rounded numbers, so that both put the same rows into the same bins. scikit-learn keeps slopes in 32 bits.
hg = HistGradientBoostingRegressor(max_iter=40, max_leaf_nodes=6, min_samples_leaf=5, l2_regularization=2.0, early_stopping=False).fit(ha[["area", "age"]], ha.price)
test("binned trees for amounts, with gaps", ["let (a, b) = halves(HOUSES)?", 'let m = train(a, Training { target: "price", learner: .Binned { rounds: 40, leaves: 6, leaf: 5, l2: 2.0 }, features: ["area", "age"], scale: .Keep })?', f'assert near_to(m.raw(b)?.data, {arr(hg.predict(hb[["area", "age"]]))}, 1e-5)'])
h2 = HistGradientBoostingClassifier(max_iter=20, max_depth=2, min_samples_leaf=5, early_stopping=False).fit(a2[["pl", "sw"]], a2.kind)
test("binned trees with two classes", ["let (a, b) = halves(IRIS)?", 'let a2 = a.filter { r => r.text("kind")? != "setosa" }?', 'let b2 = b.filter { r => r.text("kind")? != "setosa" }?', 'let m = train(a2, Training { target: "kind", learner: .Binned { rounds: 20, depth: 2, leaf: 5 }, features: ["pl", "sw"], scale: .Keep })?', f'assert near_to(m.raw(b2)?.data, {arr(h2.predict_proba(b2[["pl", "sw"]]))}, 1e-5)'])
h3 = HistGradientBoostingClassifier(max_iter=15, max_leaf_nodes=4, min_samples_leaf=5, max_bins=10, early_stopping=False).fit(a[X], a.kind)
test("binned trees with three classes and few bins", ["let (a, b) = halves(IRIS)?", 'let m = train(a, Training { target: "kind", learner: .Binned { rounds: 15, leaves: 4, leaf: 5, bins: 10 }, scale: .Keep })?', f'assert near_to(m.raw(b)?.data, {arr(h3.predict_proba(b[X]))}, 1e-5)'])
for name, model, code, slack in [("lasso", Lasso(20.0, tol=1e-12, max_iter=100000), ".Lasso { alpha: 20.0 }", 1e-7), ("elastic net", ElasticNet(5.0, l1_ratio=0.3, tol=1e-12, max_iter=100000), ".Lasso { alpha: 5.0, mix: 0.3 }", 1e-7),
    ("Huber's line", HuberRegressor(epsilon=1.2, alpha=0.5, tol=1e-9, max_iter=10000), ".Huber { alpha: 0.5, reach: 1.2 }", 1e-4),
    ("quantile line", QuantileRegressor(quantile=0.37, alpha=0.0, solver="highs"), ".Quantile { share: 0.37 }", 1e-6), ("held back quantile line", QuantileRegressor(quantile=0.83, alpha=5.0, solver="highs"), ".Quantile { share: 0.83, alpha: 5.0 }", 1e-6)]:
    hz = ha.copy(); hz.iloc[::9, hz.columns.get_loc("price")] *= 3
    g = make_pipeline(prep(), model).fit(hz[H], hz.price).predict(hb[H])
    test(name, ["let (a, b) = halves(HOUSES)?", "let y = a.numbers(\"price\")?", "for r in 0..y.len() { if r % 9 == 0 { y[r] *= 3.0 } }", 'a.put("price", .Numbers(y))?', f'let m = train(a, Training {{ target: "price", learner: {code} }})?', f"assert near_to(m.raw(b)?.data, {arr(g)}, {slack})"])
few = a[(a.kind != "virginica") | (np.arange(len(a)) % 4 == 0)]
fewer = 'let few = a.take([r for r in 0..a.rows() if a.cell("kind", r)? != .Text("virginica") || r % 4 == 0])?'
lb = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, tol=1e-12, max_iter=100000, solver="newton-cg", class_weight="balanced"))
test("balanced logistic regression", ["let (a, b) = halves(IRIS)?", fewer, 'let m = train(few, Training { target: "kind", learner: .Logistic { alpha: 1.0 }, is_balanced: true })?', f"assert near_to(m.raw(b)?.data, {arr(lb.fit(few[X], few.kind).predict_proba(b[X]))}, 1e-6)"])
two = few[few.kind != "setosa"]
test("balanced logistic regression with two classes", ["let (a, b) = halves(IRIS)?", fewer, 'let two = few.filter { r => r.text("kind")? != "setosa" }?', 'let m = train(two, Training { target: "kind", learner: .Logistic { alpha: 1.0 }, is_balanced: true })?', f"assert near_to(m.raw(b)?.data, {arr(lb.fit(two[X], two.kind).predict_proba(b[X]))}, 1e-6)"])
hw = HistGradientBoostingClassifier(max_iter=15, max_leaf_nodes=4, min_samples_leaf=5, early_stopping=False, class_weight="balanced").fit(two[X], two.kind)
test("balanced binned trees", ["let (a, b) = halves(IRIS)?", fewer, 'let two = few.filter { r => r.text("kind")? != "setosa" }?', 'let m = train(two, Training { target: "kind", learner: .Binned { rounds: 15, leaves: 4, leaf: 5 }, scale: .Keep, is_balanced: true })?', f"assert near_to(m.raw(b)?.data, {arr(hw.predict_proba(b[X]))}, 1e-5)"])
fs = [RandomForestClassifier(100, random_state=s).fit(a[X], a.kind).score(b[X], b.kind) for s in range(20)]
out.append(f"/// scikit-learn's forests score from {min(fs)} to {max(fs)} here over 20 seeds.")
test("a forest scores as well", ["let (a, b) = halves(IRIS)?", 'let m = train(a, Training { target: "kind", learner: .Forest { trees: 100 } })?', f"assert m.score(b)? >= {min(fs) - 0.02:.4f}"])
print("\n".join(out).rstrip())
