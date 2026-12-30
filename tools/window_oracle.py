"""Prints core/window_oracle_tests.blood: what pandas and SciPy say about windows, dates and tests. Development only."""
import io, math
import numpy as np, pandas as pd, scipy
from scipy import stats

rng = np.random.default_rng(5)
n = 40
rows = ["shop,x,day"]
for i in range(n):
    x = "" if rng.random() < 0.15 else f"{rng.normal(50, 20):.3f}"
    day = pd.Timestamp("2019-12-20") + pd.Timedelta(days=int(rng.integers(0, 2000)), seconds=int(rng.integers(0, 86400)))
    rows.append(f"{['Oba', 'Side', 'Kas'][rng.integers(0, 3)]},{x},{day.isoformat()}")
text = "\n".join(rows) + "\n"
t = pd.read_csv(io.StringIO(text))

def lit(x):
    x = float(x)
    if math.isnan(x): return "std.f64.NAN"
    return repr(x) if "e" in repr(x) or "." in repr(x) else repr(x) + ".0"
def arr(xs): return "[" + ", ".join(lit(x) for x in xs) + "]"
out = ["/// Written by tools/window_oracle.py from the answers of pandas %s and SciPy %s. Do not edit." % (pd.__version__, scipy.__version__), "namespace redcell", "",
       'priv const SHOPS: str = r#"' + text + '"#', "",
       "priv fn shops() -> Table fails { Error } { parse_csv(std.bytes.of_str(SHOPS), CsvReader {})? }", ""]
def test(name, body): out.extend([f'test "pandas agrees: {name}" {{', "    let t = shops()?"] + ["    " + b for b in body] + ["}", ""])
kinds = [("Count", "count"), ("Total", "sum"), ("Mean", "mean"), ("Median", "median"), ("Deviation", "std"), ("Least", "min"), ("Most", "max")]
body = []
for sum_, f in kinds:
    r = t.x.rolling(5, min_periods=0 if f == "count" else 2).agg(f)
    body.append(f'assert same(t.rolling("x", .{sum_}, Window {{ size: 5, least: 2 }})?.numbers("x {f} 5")?, {arr(r)})')
    r = t.groupby("shop").x.transform(lambda s: s.shift(1).rolling(4, min_periods=1).agg(f)) if f not in ("count", "sum") else None
    if r is not None: body.append(f'assert same(t.rolling("x", .{sum_}, Window {{ size: 4, least: 1, skip: 1, by: ["shop"] }})?.numbers("x {f} 4")?, {arr(r)})')
test("rolling", body)
body = []
for sum_, f in kinds:
    if f != "median": body.append(f'assert same(t.running("x", .{sum_}, ["shop"])?.numbers("x running {f}")?, {arr(t.groupby("shop").x.transform(lambda s: s.expanding().agg(f)))})')
test("running", body)
test("smooth", [f'assert same(t.smooth("x", 0.3, [])?.numbers("x smooth")?, {arr(t.x.ewm(alpha=0.3).mean())})', f'assert same(t.smooth("x", 0.6, ["shop"])?.numbers("x smooth")?, {arr(t.groupby("shop").x.transform(lambda s: s.ewm(alpha=0.6).mean()))})'])
g = t.groupby("shop").x
test("neighbours", [f'assert same(t.lag("x", 2, ["shop"])?.numbers("x lag 2")?, {arr(g.shift(2))})', f'assert same(t.lead("x", 1, [])?.numbers("x lead 1")?, {arr(t.x.shift(-1))})',
  f'assert same(t.change("x", 1, ["shop"])?.numbers("x change 1")?, {arr(g.diff())})', f'assert same(t.growth("x", 3, [])?.numbers("x growth 3")?, {arr(t.x.pct_change(3, fill_method=None))})',
  f'assert same(t.rank("x", ["shop"])?.numbers("x rank")?, {arr(g.rank())})', f'assert same(t.group_value("x", .Median, ["shop"])?.numbers("x median by shop")?, {arr(g.transform("median"))})'])
d = pd.to_datetime(t.day); iso = d.dt.isocalendar()
parts = [("Year", "year", d.dt.year), ("Quarter", "quarter", d.dt.quarter), ("Month", "month", d.dt.month), ("Week", "week", iso.week), ("Day", "day", d.dt.day), ("YearDay", "year day", d.dt.day_of_year), ("Weekday", "weekday", d.dt.day_of_week + 1),
  ("Weekend", "weekend", d.dt.day_of_week > 4), ("MonthEnd", "month end", d.dt.is_month_end), ("Hour", "hour", d.dt.hour), ("Minute", "minute", d.dt.minute), ("Second", "second", d.dt.second), ("Days", "days", (d - pd.Timestamp(0)) / pd.Timedelta(days=1))]
test("dates", ["let d = t.dates(\"day\", [" + ", ".join(("DatePart." if i == 0 else ".") + p[0] for i, p in enumerate(parts)) + "], .Refuse)?"] + [f'assert same(d.numbers("day {b}")?, {arr(v)})' for _, b, v in parts])

edge = [pd.Timestamp(y, m, k) for y in (1900, 1999, 2000, 2004, 2005, 2008, 2009, 2010, 2015, 2016, 2020, 2021, 2024, 2026) for m, k in ((1, 1), (1, 3), (1, 4), (2, 28), (3, 1), (12, 28), (12, 31))]
out += ['test "pandas agrees: weeks around new year" {', '    let days: Vec<str> = [' + ", ".join(f'"{x.date()}"' for x in edge) + ']', '    let t = Table.new()', '    t.put("d", .Texts([.Some(x.clone()) for x in days]))?',
  '    let d = t.dates("d", [.Week, .Days], .Refuse)?', f'    assert same(d.numbers("d week")?, {arr([x.isocalendar()[1] for x in edge])})', f'    assert same(d.numbers("d days")?, {arr([(x - pd.Timestamp(0)).days for x in edge])})', "}", ""]

def finding(call, want): return f"assert same(parts_of({call}?), {arr(want)})"
out += ["priv fn parts_of(f: Finding) -> Vec<f64> { [f.value, f.p, f.effect, f.freedom] }", ""]
def scipy_test(name, body): out.extend([f'test "SciPy agrees: {name}" {{'] + ["    " + b for b in body] + ["}", ""])
def cohen(a, b): return (np.mean(a) - np.mean(b)) / math.sqrt((np.var(a, ddof=1) * (len(a) - 1) + np.var(b, ddof=1) * (len(b) - 1)) / (len(a) + len(b) - 2))
pairs = [(rng.normal(0, 1, k).round(3), rng.normal(shift, wide, m).round(3)) for k, m, shift, wide in ((5, 7, 1, 1), (30, 22, 0.4, 2), (60, 90, 1.5, 1), (4, 200, 0, 3))]
tied = (rng.integers(0, 6, 25).astype(float), rng.integers(1, 7, 31).astype(float))
body, mw, ks = [], [], []
for a, b in pairs + [tied]:
    w = stats.ttest_ind(a, b, equal_var=False)
    body.append(finding(f"welch({arr(a)}, {arr(b)})", [w.statistic, w.pvalue, cohen(a, b), w.df]))
    lo, hi = w.confidence_interval(0.9)
    body.append(f"let r = difference_range({arr(a)}, {arr(b)}, 0.9)?"); body.append(f"assert same([r.0, r.1], {arr([lo, hi])})")
    u = stats.mannwhitneyu(a, b, method="exact" if min(len(a), len(b)) <= 8 and len(a) + len(b) <= 58 else "asymptotic")
    mw.append(finding(f"mann_whitney({arr(a)}, {arr(b)})", [u.statistic, u.pvalue, 2 * u.statistic / (len(a) * len(b)) - 1, 0]))
    k = stats.ks_2samp(a, b, method="exact")
    ks.append(finding(f"kolmogorov({arr(a)}, {arr(b)})", [k.statistic, k.pvalue, k.statistic, 0]))
lo, hi = stats.t.interval(0.95, 29, np.mean(pairs[1][0]), stats.sem(pairs[1][0]))
body += [f"let m = mean_range({arr(pairs[1][0])}, 0.95)?", f"assert same([m.0, m.1], {arr([lo, hi])})"]
scipy_test("Welch's test", body); scipy_test("Mann and Whitney's test", mw); scipy_test("Kolmogorov and Smirnov's test", ks)
a, b = rng.choice(["p", "q", "r"], 80), rng.choice(["u", "v"], 80); b = np.where((a == "p") & (rng.random(80) < 0.5), "u", b)
c = stats.chi2_contingency(pd.crosstab(a, b), correction=False)
csv = "a,b,x\n" + "\n".join(f"{x},{y},{z}" for x, y, z in zip(a, b, (rng.normal(size=80) + (a == "q") * 0.8).round(3)))
f = pd.read_csv(io.StringIO(csv)); gs = [q.x.to_numpy() for _, q in f.groupby("a")]; an = stats.f_oneway(*gs)
ssb = sum(len(q) * (q.mean() - f.x.mean()) ** 2 for q in gs); sst = ((f.x - f.x.mean()) ** 2).sum()
scipy_test("chi-square and the analysis of variance", ['let t = parse_csv(std.bytes.of_str(r#"' + csv + '"#), CsvReader {})?',
  finding('chi_square(t, "a", "b")', [c.statistic, c.pvalue, math.sqrt(c.statistic / 80), c.dof]), finding('anova(t, "x", "a")', [an.statistic, an.pvalue, ssb / sst, len(gs) - 1])])
grid = [(x, a, b) for a, b in ((0.5, 0.5), (2.0, 7.5), (300.0, 0.5), (15.0, 500.0)) for x in (1e-6, 0.02, 0.3, 0.77, 0.999)]
gam = [(x, a) for a in (0.5, 1.0, 4.5, 60.0) for x in (1e-4, 0.3, 2.0, 9.0, 55.0, 130.0)]
from scipy import special
scipy_test("special functions", [f"assert same([beta_share(q.0, q.1, q.2) for q in {'[' + ', '.join(f'({lit(x)[:-0 or None]}f64, {lit(a)}f64, {lit(b)}f64)' for x, a, b in grid) + ']'}], {arr([special.betainc(a, b, x) for x, a, b in grid])})",
  f"assert same([gamma_above(q.0, q.1) for q in {'[' + ', '.join(f'({lit(x)}f64, {lit(a)}f64)' for x, a in gam) + ']'}], {arr([special.gammaincc(a, x) for x, a in gam])})"])
print("\n".join(out).rstrip())
