"""Prints core/explore_oracle_tests.blood: what scikit-learn says about clusters, axes, curves and folds. Development only."""
import io, warnings
import numpy as np, pandas as pd, sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score, log_loss, roc_auc_score, silhouette_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
rng = np.random.default_rng(3)
def lit(x): return repr(float(x))
def arr(xs): return "[" + ", ".join(lit(x) for x in np.asarray(xs).ravel()) + "]"
c = np.array([[0, 0, 0], [6, 1, -4], [-5, 7, 2], [3, -8, 5]])
x = np.vstack([rng.normal(c[k], 1.0, (30, 3)) for k in range(4)] + [[[30, -30, 30]]]).round(3)
x = x[rng.permutation(len(x))]
f = pd.DataFrame(x, columns=["a", "b", "c"]); f["c"] = (f.c * 40 + f.a * 9).round(3)
out = ["/// Written by tools/explore_oracle.py from the answers of scikit-learn %s. Do not edit." % sklearn.__version__, "namespace redcell", "", 'priv const SPOTS: str = r#"' + f.to_csv(index=False) + '"#', "", "priv fn spots() -> Table fails { Error } { parse_csv(std.bytes.of_str(SPOTS), CsvReader {})? }", ""]
def test(name, body): out.extend([f'test "scikit-learn agrees: {name}" {{'] + ["    " + b for b in body] + ["}", ""])
z = StandardScaler().fit_transform(f)
k = KMeans(5, n_init=20, random_state=0).fit(z)
test("clusters", ["let c = find_clusters(spots()?, Clustering { count: 5, tries: 10 })?", f"assert near_to([c.spread], [{lit(k.inertia_)}], 1e-9)", "let sizes = c.sizes.clone()", "sizes.sort_unstable()", f"assert sizes == {sorted(np.bincount(k.labels_).tolist())}", f"assert near_to([c.silhouette(spots()?, 1000)?], [{lit(silhouette_score(z, k.labels_))}], 1e-9)"])
p = PCA(3).fit(z); s = np.sign(p.components_[np.arange(3), np.abs(p.components_).argmax(1)])
test("main axes", ["let a = find_axes(spots()?, [], 3, .Standard)?", f"assert near_to(a.shares, {arr(p.explained_variance_ratio_)}, 1e-9)", f"assert near_to(a.directions.data, {arr(p.components_ * s[:, None])}, 1e-8)", f'assert near_to(a.apply(spots()?)?.numbers("axis 1")?, {arr(p.transform(z)[:, 0] * s[0])}, 1e-8)'])
iso = [(-IsolationForest(n_estimators=300, random_state=q).fit(f).score_samples(f)) for q in range(5)]
test("odd rows", ["let odd = find_odd(spots()?, [], 300, 1)?.scores(spots()?)?", f"assert correlation(odd, {arr(np.mean(iso, 0))})? > {min(np.corrcoef(a, np.mean(iso, 0))[0, 1] for a in iso) - 0.01:.4f}", f"let top: u64 = 0", "for r in 1..odd.len() { if odd[r] > odd[top] { top = r } }", f"assert top == {int(np.argmax(np.mean(iso, 0)))}", f"assert std.f64.abs(odd[top] - {lit(np.mean([a.max() for a in iso]))}) < 0.04"])
q = rng.uniform(0, 1, 60).round(2); y = rng.uniform(0, 1, 60) < q ** 2; at = np.linspace(0, 1, 23)
test("rising curves", [f"let c = learn_curve({arr(q)}, [{', '.join('true' if v else 'false' for v in y)}], .Stairs)?", f"let at: Vec<f64> = {arr(at)}", f"assert near_to([on_curve(c, p) for p in at], {arr(IsotonicRegression(out_of_bounds='clip').fit(q, y).predict(at))}, 1e-12)"])
def split(n, folds, gap): return [(a.tolist(), b.tolist()) for a, b in TimeSeriesSplit(folds, gap=gap).split(np.zeros(n))]
body = ["let t = Table.new()", 't.put("day", .Numbers([i.to_f64() for i in 0..23u64]))?', 'let f = t.folds(Folds { count: 4, time: "day", gap: 2 }, "")?']
for i, (a, b) in enumerate(split(23, 4, 2)): body.append(f"assert f[{i}].learn == {a} && f[{i}].check == {b}")
test("folds in time", body)
g = rng.dirichlet([1, 1, 1], 50).round(3); g = g / g.sum(1, keepdims=True); w = rng.integers(0, 3, 50)
body = [f"let said = Matrix {{ rows: 50, cols: 3, data: {arr(g)} }}", f"let true_ones: Vec<u64> = {w.tolist()}", 'let truth: Data = .Texts([.Some("$k") for k in true_ones])', 'let names: Vec<str> = ["0", "1", "2"]']
for m, v in [("Surprise", -log_loss(w, g)), ("Area", roc_auc_score(w, g, multi_class="ovr")), ("F1", f1_score(w, g.argmax(1), average="macro")), ("Usual", (w == g.argmax(1)).mean())]: body.append(f"assert near_to([measured(names, said, truth, .{m})?], [{lit(v)}], 1e-9)")
test("measures", body)
print("\n".join(out).rstrip())
