"""Prints core/table_oracle_tests.blood: the answers of pandas for a small, awkward table. Development only."""
import io, math
import numpy as np, pandas as pd

rng = np.random.default_rng(3)
n = 40
rows = ["city,age,income,score"]
for i in range(n):
    city = ["Alanya", "Ankara", "İzmir", ""][rng.integers(0, 4)]
    age = "" if rng.random() < 0.15 else str(rng.integers(18, 80))
    income = "NA" if rng.random() < 0.1 else f"{rng.lognormal(8, 1):.2f}"
    rows.append(f"{city},{age},{income},{rng.integers(0, 6)}")
text = "\n".join(rows) + "\n"
t = pd.read_csv(io.StringIO(text))
num = ["age", "income", "score"]

def lit(x):
    x = float(x)
    return "std.f64.NAN" if math.isnan(x) else (repr(x) if "e" in repr(x) or "." in repr(x) else repr(x) + ".0")
def arr(xs): return "[" + ", ".join(lit(x) for x in xs) + "]"

out = ["/// Written by tools/table_oracle.py from the answers of pandas %s. Do not edit." % pd.__version__, "namespace redcell", "",
       'priv const PEOPLE: str = r#"' + text + '"#', "",
       "priv fn same(got: [f64], want: [f64]) -> bool {",
       "    if got.len() != want.len() { return false }",
       "    for i in 0..got.len() {",
       "        if std.f64.is_nan(got[i]) != std.f64.is_nan(want[i]) { return false }",
       "        if std.f64.abs(got[i] - want[i]) > 1e-9 * std.f64.max(1.0, std.f64.abs(want[i])) { return false }",
       "    }", "    true", "}", "",
       "priv fn people() -> Table fails { Error } { parse_csv(std.bytes.of_str(PEOPLE), CsvReader {})? }", ""]
d = t[num].describe().T
def test(name, body): out.extend([f'test "pandas agrees: {name}" {{', "    let t = people()?"] + ["    " + b for b in body] + ["}", ""])
test("describe", ["let d = t.describe()?"] + [f'assert same(d.numbers("{c}")?, {arr(d[c])})' for c in ["count","mean","std","min","25%","50%","75%","max"]]
     + [f'assert same(d.numbers("skew")?, {arr(t[num].skew())})', f'assert same(d.numbers("kurtosis")?, {arr(t[num].kurt())})'])
for link, m in [("Straight", "pearson"), ("Ranked", "spearman")]:
    c = t[num].corr(m)
    test(f"{m} correlation", [f"let c = t.correlations(.{link})?"] + [f'assert same(c.numbers("{k}")?, {arr(c[k])})' for k in num])
g = t.groupby("city", dropna=False, sort=False).agg(c=("age","count"), m=("age","mean"), s=("income","sum"), sd=("income","std"), md=("income","median"), u=("score","nunique"))
test("groupby", ['let g = t.group(["city"], [("age", .Count), ("age", .Mean), ("income", .Total), ("income", .Deviation), ("income", .Median), ("score", .Distinct)])?']
     + [f'assert same(g.numbers("{k}")?, {arr(g[c])})' for c, k in [("c","age count"),("m","age mean"),("s","income sum"),("sd","income std"),("md","income median"),("u","score distinct")]])
s = t.sort_values(["score", "age"], ascending=[False, True], kind="stable")
test("sort", ['let s = t.sort([("score", .Down), ("age", .Up)])?', f'assert same(s.numbers("age")?, {arr(s["age"])})', f'assert same(s.numbers("score")?, {arr(s["score"])})'])
test("fill", [f'assert same(t.fill("age", .Mean)?.numbers("age")?, {arr(t.age.fillna(t.age.mean()))})',
  f'assert same(t.fill("age", .Median)?.numbers("age")?, {arr(t.age.fillna(t.age.median()))})',
  f'assert same(t.fill("age", .Above)?.numbers("age")?, {arr(t.age.ffill())})',
  f'assert same(t.fill("age", .Below)?.numbers("age")?, {arr(t.age.bfill())})',
  f'assert same(t.fill("income", .Between)?.numbers("income")?, {arr(t.income.interpolate(limit_area="inside"))})'])
p = t.pivot_table(index="score", columns="city", values="income", aggfunc="mean", sort=False)
order = list(t.score.drop_duplicates())
test("pivot", ['let p = t.pivot("score", "city", "income", .Mean)?'] + [f'assert same(p.numbers("{c}")?, {arr(p.reindex(order)[c])})' for c in p.columns])
other = pd.DataFrame({"city": ["Alanya", "İzmir", "Bursa", "Alanya"], "code": [7.0, 35.0, 16.0, 77.0]})
known = t[t.city.notna()]
j = known.merge(other, on="city", how="inner"); l = known.merge(other, on="city", how="left")
test("join", ['let known = t.drop_missing(["city"])?', 'let other = parse_csv(std.bytes.of_str("city,code\\nAlanya,7\\nİzmir,35\\nBursa,16\\nAlanya,77\\n"), CsvReader {})?',
  'let j = known.join(other, ["city"], .Both)?', f'assert same(j.numbers("age")?, {arr(j.age)})', f'assert same(j.numbers("code")?, {arr(j.code)})',
  'let l = known.join(other, ["city"], .Left)?', f'assert same(l.numbers("code")?, {arr(l.code)})', f'assert known.join(other, ["city"], .All)?.rows() == {len(known.merge(other, on="city", how="outer"))}'])
q1, q3 = t.income.quantile(.25), t.income.quantile(.75)
o = [i for i, v in enumerate(t.income) if v < q1 - 1.5*(q3-q1) or v > q3 + 1.5*(q3-q1)]
test("outliers", [f'assert t.outliers("income", 1.5)? == {o}'])
vc = t.city.value_counts()
test("value counts", ['let v = t.value_counts("city")?', f'assert same(v.numbers("count")?, {arr(vc)})'])
print("\n".join(out).rstrip())
