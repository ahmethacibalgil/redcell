# redcell

Data science in [Blood](https://github.com/anomalyco/blood), from a messy CSV file to a trained and saved model, in one package. No Python at run time.

![A report where each dot is a tested case](docs/report.png)

| Step | What it does |
|---|---|
| 1. Look | reads CSV, summary, missing cells, correlations, outliers, repeated rows, a profile page with warnings in plain words |
| 2. Clean | select, filter, fill, tidy, dates, sort, group, join, pivot, melt, rolling windows, lags, ranks |
| 3. Draw | histogram, scatter, lines, bars, boxes, correlation map |
| 4. Prepare | split, scaling, one column per category, target means, words, logs, choice of columns, all learned from the training rows only |
| 5. Train | linear (ridge, lasso, elastic net, Huber, quantile) and logistic regression, nearest neighbors, decision tree, random forest, gradient boosting, and a search that tries them all |
| 6. Measure | confusion matrix, precision, recall, F1, ROC, cross-checks by group or time, reports you can click, calibrated chances, intervals, what the model relies on |
| 7. Save | models as plain JSON that runs no code when opened, and that know when new rows no longer look like the old ones |

> [!WARNING]
> **Early version (`v0.2.0`).** Any version before `1.0.0` may change the API. Tested with Blood 0.0.26 on macOS arm64 and on Linux x86_64 and arm64.

## The report

A confusion matrix tells you that a model made 13 mistakes. This report shows you which 13. Every tested row is a dot. Drag the threshold and the matrix, the ROC marker and the cost change with it. Click a dot to see its values and what pushed the model to its answer.

Models of amounts, such as prices, have a report of their own: true against predicted, with the largest misses first.

![A report where each dot is a flat and its predicted price](docs/prices.png)

Each is one HTML file that loads nothing from the network. **It contains the rows the model was tested on**, so do not share it if they are private.

## Install

```sh
blood pkg add github:ahmethacibalgil/redcell@v0.2.0 --name redcell --path core --caps .Fs,.Scheduler
```

Your own `package.blood` has to allow both too: `caps: [.Fs, .Scheduler, .Stdio]`. `.Fs` is for the functions that read and write files, `.Scheduler` for the calls that end in `_wide`. Nothing in the package opens the network.

## Quick start

`main.blood` of a project with `namespace app`:

```blood
namespace app

const FLATS: str = "area,town,price\n50,Oba,100\n70,Oba,140\n90,Kestel,170\n60,Kestel,115\n80,Oba,160\n"

pub fn main() -> u8 fails { redcell.Error, std.sys.IoError } {
    provide { std.sys.Host } {
        let flats = redcell.parse_csv(std.bytes.of_str(FLATS), redcell.CsvReader {})?
        let model = redcell.train(flats, redcell.Training { target: "price", learner: .Line {} })?
        std.sys.Stdio.write_out(flats.group(["town"], [("price", .Mean)])?.show(5))?
        std.sys.write_text("prices.html", model.amount_exam(flats, "Flats")?.html()?)?
        0
    }
}
```

`blood run app.main` prints the mean price per town and writes a report to open in a browser.

## Try it

You need [Blood](https://github.com/anomalyco/blood) 0.0.26.

```sh
git clone https://github.com/ahmethacibalgil/redcell
cd redcell
blood run demo.main
```

This cleans 607 invented flats, compares models and writes `model.json` and seven pages, from `profile.html` to `drift.html`. The code is in [examples/demo/main.blood](examples/demo/main.blood).

[examples/decisions](examples/decisions/main.blood) joins a model with [blood-cel](https://github.com/ahmethacibalgil/blood-cel): the model gives the chance of a sale, and rules in [a text file](examples/decisions/rules.txt) say what to do with it. Change a rule and run it again, without compiling. A rule with a mistake is refused at the start. Run it in its own folder:

```sh
cd examples/decisions
blood pkg lock
blood run decisions.main
```

A first program:

```blood
let t = redcell.read_csv("flats.csv", redcell.CsvReader {})?
let (learn, unseen) = t.drop_repeats([])?.split(redcell.Split { share: 0.3, even: "sold" })?
let model = redcell.train(learn, redcell.Training { target: "sold", learner: .Forest {} })?
let report = model.exam(unseen, "yes", "Which flats does this model get wrong?")?.html()?
```

## The main calls

| Call | What it gives |
|---|---|
| `read_csv(path, CsvReader {})`, `parse_csv(bytes, ...)` | A `Table` |
| `t.info()`, `t.describe()`, `t.warnings()`, `t.profile(title)` | What is in the table and what looks wrong |
| `t.filter`, `t.fill`, `t.sort`, `t.group`, `t.join`, `t.pivot`, `t.split` | A new `Table`; only `t.put` and `t.join_here` change one |
| `t.rolling`, `t.lag`, `t.smooth`, `t.rank`, `t.group_value`, `t.dates` | The table with one or more new columns |
| `welch`, `mann_whitney`, `chi_square`, `anova`, `difference_range` | Whether groups differ, and by how much |
| `t.histogram`, `t.scatter`, `t.lines`, `t.bars`, `t.boxes`, `t.heat` | A `Chart`, with `chart.svg()` |
| `train(t, Training { target, learner })`, `train_wide(...)` | A `Model`. Learners: `.Line`, `.Lasso`, `.Huber`, `.Quantile`, `.Logistic`, `.Neighbors`, `.Tree`, `.Forest`, `.Boost`, `.Binned` |
| `t.choose(Choosing { target })` | Which columns can go, and why |
| `automl(t, AutoMl { target })`, `tune(t, ways, Search {})` | A board of tried ways, and the best model |
| `find_clusters`, `find_axes`, `find_odd` | Groups, main directions and odd rows, without a target |
| `m.predict(t)`, `m.chances(t, class)`, `m.effects(t, class)`, `m.score(t)` | Answers, chances, and what pushed them |
| `m.exam(t, class, title)`, `m.amount_exam(t, title)` | The report, with `.html()` |
| `m.importance`, `m.partial`, `m.credit`, `m.insight(t, title)` | What the model relies on |
| `m.calibrate(t, .Smooth)`, `train_with_margins`, `m.intervals(t, 0.9)` | Chances that come true as often as they say, and intervals that hold in 90% of cases |
| `m.drift(t)` | How new rows differ from the training rows, with `.notes()` and `.html(title)` |
| `write_model(m, path)`, `read_model(path)` | The model as JSON |

Every failure is a `redcell.Error` to branch on, and `e.message()` says it in a sentence, such as `there is no column "price"`. Only the calls that take a path can also fail with `std.sys.IoError`.

## Coming from Python

| Python | Here |
|---|---|
| `pd.read_csv(p)` | `read_csv(p, CsvReader {})` |
| `df.head()`, `df.info()`, `df.describe()` | `t.head(5)`, `t.info()`, `t.describe()` |
| `df.corr("spearman")` | `t.correlations(.Ranked)` |
| `df["a"].value_counts()` | `t.value_counts("a")` |
| `df[df.age > 30]` | `t.filter { r => r.number("age")? > 30.0 }` |
| `df["age"].fillna(df["age"].median())` | `t.fill("age", .Median)` |
| `df.drop_duplicates()`, `df.dropna()` | `t.drop_repeats([])`, `t.drop_missing([])` |
| `df.groupby("city")["age"].mean()` | `t.group(["city"], [("age", .Mean)])` |
| `a.merge(b, on="id", how="left")` | `a.join(b, ["id"], .Left)` |
| `df.pivot_table(...)`, `df.melt(...)` | `t.pivot(...)`, `t.melt(...)` |
| `plt.hist`, `plt.scatter`, `sns.heatmap` | `t.histogram`, `t.scatter`, `t.heat` |
| `train_test_split(..., stratify=y)` | `t.split(Split { even: "y" })` |
| `make_pipeline(StandardScaler(), LogisticRegression())` | `train(t, Training { target: "y", learner: .Logistic {} })` |
| `GradientBoostingClassifier()` | `.Boost {}` |
| `HistGradientBoostingClassifier()`, LightGBM | `train_wide` with `.Binned {}` |
| `Lasso()`, `ElasticNet()`, `HuberRegressor()`, `QuantileRegressor()` | `.Lasso`, `.Lasso { mix }`, `.Huber`, `.Quantile` |
| `class_weight="balanced"` | `is_balanced: true` |
| `TargetEncoder`, `TfidfVectorizer`, `PowerTransformer` | `Training { steps: [("town", .Target {})] }`, `.Words`, `.Bend` |
| `KMeans`, `PCA`, `IsolationForest` | `find_clusters`, `find_axes`, `find_odd` |
| `df.a.rolling(7).mean()`, `df.a.shift(1)` | `t.rolling("a", .Mean, Window { size: 7 })`, `t.lag("a", 1, [])` |
| `RandomForestClassifier(n_jobs=-1)` | `train_wide` with `.Forest {}` |
| `cross_val_score` | `cross_check` |
| `GroupKFold`, `TimeSeriesSplit` | `Folds { group: "id" }`, `Folds { time: "day" }` |
| `GridSearchCV`, `HalvingRandomSearchCV`, Optuna | `tune`, `automl` |
| `CalibratedClassifierCV`, MAPIE | `m.calibrate`, `train_with_margins` |
| `permutation_importance`, `partial_dependence`, SHAP | `m.importance`, `m.partial`, `m.credit` |
| `scipy.stats.ttest_ind` | `welch` |
| `confusion_matrix`, `classification_report` | `confusion(truth, answers)`, `.scores()` |
| `joblib.dump`, `joblib.load` | `write_model`, `read_model` |

Different on purpose:

- A key that is missing joins nothing. pandas joins missing keys with each other.
- Texts such as `00712` or `+90555` and whole numbers with more than 15 digits stay texts, so codes keep every digit. A code that reads as a number, such as `12E4` or the version `1.10`, does not: name its column in `CsvReader { texts: ["sku"] }`.
- `group` keeps the rows with a missing key, as a group of their own, and `pivot` puts them in a column called `(missing)`.
- To a model, `True` and `true` are one category, and so are `1.50` and `1.5`. Otherwise the same cell could mean two things in two files.
- `Logistic { alpha }` is scikit-learn's new `alpha`, or `1 / C` in older code.

## How it is tested

Results are compared with pandas 3.1.2 and scikit-learn 1.10.0 on small tables: summaries, correlations, fills, groups, joins, pivots, sorting, windows, recipe steps, tests of groups, all models but the forests, clusters, main axes, calibration, folds, and all scores. A forest depends on chance, so it only has to score as well as scikit-learn's. `credit` is checked against Shapley values added up over every order. The scripts in `tools/` made the expected values. Other tests feed random text through CSV and damaged files to `open_model`, also under Blood's fuzzer. `core/adversarial_tests.blood` puts script and markup into every title, name and cell, and checks that no page gains a tag.

## Speed

100,000 rows and 5 columns on one Apple laptop, the median of three runs, `--release` build against pandas and scikit-learn (forest on one core):

| | redcell | Python |
|---|---|---|
| read CSV | 17 ms | 10 ms |
| describe | 25 ms | 6 ms |
| group | 10 ms | 5 ms |
| sort | 12 ms | 7 ms |
| drop repeats | 24 ms | 10 ms |
| logistic regression | 92 ms | 61 ms |
| forest of 100 trees, 10,000 rows | 461 ms | 460 ms |
| the same forest on all 10 cores (`train_wide`) | 84 ms | 117 ms |

Python is faster at the table work and at logistic regression. The forests are about even on one core, and redcell's is faster on all cores. What you get instead is one program of about 1 MB with nothing to install. To measure again, with pandas and scikit-learn installed:

```sh
python3 tools/bench.py              # writes bench.csv and times Python
blood build bench.main --release && ./bench
```

How the main steps grow, medians from `blood bench benchmarks` on the same laptop:

| Rows | 100 | 10,000 | 100,000 |
|---|---|---|---|
| read CSV, 5 columns | 17 µs | 1.5 ms | 15 ms |
| mean and median per group | 6 µs | 0.6 ms | 7.3 ms |
| ridge regression | 18 µs | 2.1 ms | 24 ms |

An HTML report takes 45 µs for 100 tested rows, 0.4 ms for 1000 and 1.8 ms for 5000.

## Files from strangers

- Texts from the data cannot become markup or script in a chart, a page or a report. The pages load nothing from the network.
- `read_csv` stops at `max_cells`. Long names are cut in charts, so that they cannot fill the page.
- A saved model is data. Opening one runs no code, and a damaged one is refused.
- A saved model holds limits, middles and common texts of its training columns, to compare new rows with. Do not share it if those are private.
- What is not covered: the size of a CSV file in bytes. See the limits below.

## Limits

- Everything is held in memory. Only the calls that end in `_wide` use more than one core. They give the same result as those on one core.
- `read_csv` stops at 100 million cells unless you raise `max_cells`.
- A scatter plot draws 5000 rows at most and says so in its title. The reports draw every tested row, so test on thousands of rows, not millions.
- No deep learning, no GPU, no Excel or Parquet.
- `csv` writes texts as they are. If strangers wrote them, one that starts with `=` can run as a formula in a spreadsheet program. `csv_with(CsvWriter { is_guarded: true })` puts a `'` in front of those.
- `open_model` takes files up to 256 MB, and `open_model_with` takes a limit of your own.
- A matrix, a join or a pivot holds at most 250 million numbers. Anything larger is refused with `TooLarge` before memory is taken.
- It cannot open Python's pickle or joblib files.
- A saved `Neighbors` model holds all training rows. With many columns it compares each row with nearly all of them.
- A call that adds a column copies the table, texts too. On millions of rows select the columns you need first, or use `join_here`.
- `credit` compares each answer with every row of `among`. 50 to 200 of those are plenty.
- What pushed the model is exact for the model, but it does not tell you what causes what.

## Development

```sh
blood check && blood test redcell && blood lint
blood test redcell --engine vm --fuzz 30s
blood bench benchmarks      # the main steps at three sizes
sh tools/install_test.sh    # installs it from Git into an empty project
```

## License

MIT, see [LICENSE](LICENSE).
