"""Prints core/steps_oracle_tests.blood: what scikit-learn makes of columns with steps. Development only."""
import io, math
import numpy as np, pandas as pd, sklearn
from sklearn.preprocessing import PowerTransformer, QuantileTransformer, RobustScaler, TargetEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

rng = np.random.default_rng(11)
n = 60
words = ["sea", "view", "garden", "pool", "new", "near", "beach", "quiet", "centre", "ev"]
f = pd.DataFrame({"x": rng.lognormal(3, 1, n).round(3), "z": (rng.normal(0, 4, n) - rng.exponential(3, n)).round(3), "town": rng.choice(["Oba", "Side", "Kas", "Kemer", "Mut"], n),
  "note": [" ".join(rng.choice(words, rng.integers(1, 7))) for _ in range(n)], "kind": rng.choice(["a", "b", "c"], n)})
f["y"] = (f.x * 0.3 + (f.town == "Oba") * 9 + rng.normal(size=n)).round(3)
text = f.to_csv(index=False)
f = pd.read_csv(io.StringIO(text))
def lit(x):
    x = float(x)
    if math.isnan(x): return "std.f64.NAN"
    return repr(x) if "e" in repr(x) or "." in repr(x) else repr(x) + ".0"
def arr(xs): return "[" + ", ".join(lit(x) for x in xs) + "]"
out = ["/// Written by tools/steps_oracle.py from the answers of scikit-learn %s. Do not edit." % sklearn.__version__, "namespace redcell", "",
  'priv const HOMES: str = r#"' + text + '"#', "",
  "priv fn close(got: [f64], want: [f64], reach: f64) -> bool {", "    if got.len() != want.len() { return false }", "    for i in 0..got.len() { if !(std.f64.abs(got[i] - want[i]) <= reach * std.f64.max(1.0, std.f64.abs(want[i]))) { return false } }", "    true", "}", "",
  "/// What the columns become, for a target of amounts or of classes.",
  "priv fn made(names: [str], steps: [(str, Step)], scale: Scale, target: str) -> Matrix fails { Error } {", "    let t = parse_csv(std.bytes.of_str(HOMES), CsvReader {})?",
  "    let classes = if target == \"y\" { [] } else { plain_values(t.data(target)?) }",
  "    let y = if classes.is_empty() { t.numbers(target)? } else { [k.to_f64() for k in class_numbers(t, target, classes)?] }",
  "    learn_recipe(t, names, scale, steps, Goal { classes: classes.len(), y })?.apply(t)?", "}", ""]
def test(name, body): out.extend([f'test "scikit-learn agrees: {name}" {{'] + ["    " + b for b in body] + ["}", ""])
def flat(m): return np.asarray(m, dtype=float).ravel()
body = []
for c in "xz":
    p = PowerTransformer(standardize=True).fit(f[[c]])
    body.append(f'assert close(made(["{c}"], [("{c}", .Bend)], .Standard, "y")?.data, {arr(flat(p.transform(f[[c]])))}, 1e-5)')
test("bent columns", body)
test("ranks like a bell curve", [f'assert close(made(["x"], [("x", .Ranks {{ points: {k} }})], .Keep, "y")?.data, {arr(flat(QuantileTransformer(n_quantiles=k, output_distribution="normal").fit_transform(f[["x"]])))}, 1e-6)' for k in (60, 9)])
test("robust scale", [f'assert close(made(["x"], [("x", .Robust)], .Standard, "y")?.data, {arr(flat(RobustScaler().fit_transform(f[["x"]])))}, 1e-12)'])
v = TfidfVectorizer(max_features=8, min_df=3, lowercase=True)
m = v.fit_transform(f.note).toarray()
test("words", [f'assert close(made(["note"], [("note", .Words {{ most: 8, least: 3 }})], .Keep, "y")?.data, {arr(flat(m))}, 1e-12)'])
e = TargetEncoder(smooth=7.0, target_type="continuous").fit(f[["town"]], f.y)
c = TargetEncoder(smooth=2.5, target_type="multiclass").fit(f[["town"]], f.kind)
test("target means", [f'assert close(made(["town"], [("town", .Target {{ weight: 7.0 }})], .Keep, "y")?.data, {arr(flat(e.transform(f[["town"]])))}, 1e-12)',
  f'assert close(made(["town"], [("town", .Target {{ weight: 2.5 }})], .Keep, "kind")?.data, {arr(flat(c.transform(f[["town"]])))}, 1e-12)'])
lo, hi = f.x.quantile(.05), f.x.quantile(.9)
cl = f.x.clip(lo, hi); po = np.column_stack([f.x, f.x ** 2, f.x ** 3, f.x * f.z])
st = lambda a: (a - a.mean(0)) / a.std(0)
test("clips, logs, powers and products", [f'assert close(made(["x"], [("x", .Clip {{ low: 0.05, high: 0.9 }}), ("x", .Log)], .Standard, "y")?.data, {arr(st(np.log1p(cl.to_numpy())))}, 1e-10)',
  f'assert close(made(["x"], [("x", .Powers {{ degree: 3 }}), ("x", .Times {{ other: "z" }})], .Standard, "y")?.data, {arr(flat(st(po)))}, 1e-9)'])
print("\n".join(out).rstrip())
