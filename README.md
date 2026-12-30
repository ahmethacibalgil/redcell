# redcell

Data science in [Blood](https://github.com/anomalyco/blood), from a messy CSV file to a trained and saved model, in one package. No Python at run time.

![A report where each dot is a tested case](docs/report.png)

| Step | What it does |
|---|---|
| 1. Look | reads CSV, summary, missing cells, correlations, outliers, repeated rows, a profile page with warnings in plain words |
| 2. Clean | select, filter, fill, tidy, dates, sort, group, join, pivot, melt |
| 3. Draw | histogram, scatter, lines, bars, boxes, correlation map |
| 4. Prepare | split, scaling, one column per category, all learned from the training rows only |
| 5. Train | linear (ridge) and logistic regression, nearest neighbors, decision tree, random forest, gradient boosting |
| 6. Measure | confusion matrix, precision, recall, F1, ROC, cross-checks, reports you can click, for classes and for amounts |
| 7. Save | models as plain JSON that runs no code when opened |

> [!WARNING]
> **Pre-alpha (`v0.0.1`).** Any version before `1.0.0` may change the API. Tested with Blood 0.0.26 on macOS arm64 and Linux arm64.

## The report

A confusion matrix tells you that a model made 13 mistakes. This report shows you which 13. Every tested row is a dot. Drag the threshold and the matrix, the ROC marker and the cost change with it. Click a dot to see its values and what pushed the model to its answer.

Models of amounts, such as prices, have a report of their own: true against predicted, with the largest misses first.

![A report where each dot is a flat and its predicted price](docs/prices.png)

Each is one HTML file that loads nothing from the network. **It contains the rows the model was tested on**, so do not share it if they are private.

## Install

```sh
blood pkg add github:ahmethacibalgil/redcell@v0.0.1 --name redcell --path core --caps .Fs,.Scheduler
```

Your own `package.blood` has to allow both too: `caps: [.Fs, .Scheduler, .Stdio]`. `.Fs` is for the four functions that read and write files, `.Scheduler` for `train_wide`. Nothing in the package opens the network.

## Try it

You need [Blood](https://github.com/anomalyco/blood) 0.0.26.

```sh
git clone https://github.com/ahmethacibalgil/redcell
cd redcell
blood run demo.main
```

This cleans 607 invented flats, compares five models and writes `profile.html`, `charts.html`, `report.html`, `prices.html` and `model.json`. The code is in [examples/demo/main.blood](examples/demo/main.blood).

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
| `RandomForestClassifier(n_jobs=-1)` | `train_wide` with `.Forest {}` |
| `cross_val_score` | `cross_check` |
| `confusion_matrix`, `classification_report` | `confusion(truth, answers)`, `.scores()` |
| `joblib.dump`, `joblib.load` | `write_model`, `read_model` |

Different on purpose:

- A key that is missing joins nothing. pandas joins missing keys with each other.
- Texts such as `00712` or `+90555` and whole numbers with more than 15 digits stay texts, so codes keep every digit. A code that reads as a number, such as `12E4` or the version `1.10`, does not: name its column in `CsvReader { texts: ["sku"] }`.
- `group` keeps the rows with a missing key, as a group of their own, and `pivot` puts them in a column called `(missing)`.
- To a model, `True` and `true` are one category, and so are `1.50` and `1.5`. Otherwise the same cell could mean two things in two files.
- `Logistic { alpha }` is scikit-learn's new `alpha`, or `1 / C` in older code.

## How it is tested

Results are compared with pandas 3.1.2 and scikit-learn 1.10.0 on small tables: summaries, correlations, fills, groups, joins, pivots, sorting, all models but the forest, and all scores. A forest depends on chance, so it only has to score as well as scikit-learn's. The scripts in `tools/` made the expected values. Other tests feed random text through CSV and damaged files to `open_model`, also under Blood's fuzzer.

```sh
blood check && blood test redcell && blood lint
blood test redcell --engine vm --fuzz 30s
```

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

## Limits

- Everything is held in memory. Only `train_wide` uses more than one core.
- `read_csv` stops at 100 million cells unless you raise `max_cells`.
- A scatter plot draws 5000 rows at most and says so in its title. The reports draw every tested row, so test on thousands of rows, not millions.
- No deep learning, no GPU, no Excel or Parquet.
- `csv` writes texts as they are. If strangers wrote them, one that starts with `=` can run as a formula in a spreadsheet program.
- `open_model` checks a file but does not limit its size. Check that first if strangers can send you models.
- It cannot open Python's pickle or joblib files.
- `Neighbors` compares each row with every training row, and its saved model holds those rows.
- What pushed the model is exact for the model, but it does not tell you what causes what.

MIT
