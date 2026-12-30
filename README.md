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
> **Early version (`v0.1.0`).** Any version before `1.0.0` may change the API. Tested with Blood 0.0.26 on macOS arm64 and on Linux x86_64 and arm64.

## The report

A confusion matrix tells you that a model made 13 mistakes. This report shows you which 13. Every tested row is a dot. Drag the threshold and the matrix, the ROC marker and the cost change with it. Click a dot to see its values and what pushed the model to its answer.

Models of amounts, such as prices, have a report of their own: true against predicted, with the largest misses first.

![A report where each dot is a flat and its predicted price](docs/prices.png)

Each is one HTML file that loads nothing from the network. **It contains the rows the model was tested on**, so do not share it if they are private.

## Install

```sh
blood pkg add github:ahmethacibalgil/redcell@v0.1.0 --name redcell --path core --caps .Fs,.Scheduler
```

Your own `package.blood` has to allow both too: `caps: [.Fs, .Scheduler, .Stdio]`. `.Fs` is for the four functions that read and write files, `.Scheduler` for `train_wide`. Nothing in the package opens the network.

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

## The main calls

| Call | What it gives |
|---|---|
| `read_csv(path, CsvReader {})`, `parse_csv(bytes, ...)` | A `Table` |
| `t.info()`, `t.describe()`, `t.warnings()`, `t.profile(title)` | What is in the table and what looks wrong |
| `t.filter`, `t.fill`, `t.sort`, `t.group`, `t.join`, `t.pivot`, `t.split` | A new `Table`; only `t.put` changes one |
| `t.histogram`, `t.scatter`, `t.lines`, `t.bars`, `t.boxes`, `t.heat` | A `Chart`, with `chart.svg()` |
| `train(t, Training { target, learner })`, `train_wide(...)` | A `Model`. Learners: `.Line`, `.Logistic`, `.Neighbors`, `.Tree`, `.Forest`, `.Boost` |
| `m.predict(t)`, `m.chances(t, class)`, `m.effects(t, class)`, `m.score(t)` | Answers, chances, and what pushed them |
| `m.exam(t, class, title)`, `m.amount_exam(t, title)` | The report, with `.html()` |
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

Results are compared with pandas 3.1.2 and scikit-learn 1.10.0 on small tables: summaries, correlations, fills, groups, joins, pivots, sorting, all models but the forest, and all scores. A forest depends on chance, so it only has to score as well as scikit-learn's. The scripts in `tools/` made the expected values. Other tests feed random text through CSV and damaged files to `open_model`, also under Blood's fuzzer. `core/adversarial_tests.blood` puts script and markup into every title, name and cell, and checks that no page gains a tag.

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
- What is not covered: the size of a CSV file in bytes. See the limits below.

## Limits

- Everything is held in memory. Only `train_wide` and `read_csv_wide` use more than one core.
- `read_csv` stops at 100 million cells unless you raise `max_cells`.
- A scatter plot draws 5000 rows at most and says so in its title. The reports draw every tested row, so test on thousands of rows, not millions.
- No deep learning, no GPU, no Excel or Parquet.
- `csv` writes texts as they are. If strangers wrote them, one that starts with `=` can run as a formula in a spreadsheet program. `csv_with(CsvWriter { is_guarded: true })` puts a `'` in front of those.
- `open_model` takes files up to 256 MB, and `open_model_with` takes a limit of your own.
- A matrix, a join or a pivot holds at most 250 million numbers. Anything larger is refused with `TooLarge` before memory is taken.
- It cannot open Python's pickle or joblib files.
- A saved `Neighbors` model holds all training rows. With many columns it compares each row with nearly all of them.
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
