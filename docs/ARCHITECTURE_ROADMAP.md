# Architecture and roadmap

One package, pure Blood, no network, no foreign code. Python is only used in `tools/` to make expected values and to compare speed.

## Rules for every change

- Results of existing calls stay the same unless a bug is fixed. New public options get defaults; public enums do not grow, new choices get new enums.
- Everything a model needs is learned from the training rows only and stored in `Model`. A saved model is data. Files from `v0.1.0` still open.
- A size that a stranger controls is checked before memory is taken for it.
- A speed claim needs a median measured against pandas or scikit-learn on the same machine.
- Gate: `blood check && blood test redcell && blood lint && blood test redcell --engine vm --fuzz 30s && blood bench benchmarks && sh tools/install_test.sh`.

## How it is built

| File | Holds |
|---|---|
| `table`, `keys` | Columns, and whole numbers that stand for cells: sorting, grouping, joining and finding repeats all use them |
| `read` | CSV in one pass over positions, texts only made for text columns |
| `numbers`, `inspect`, `clean`, `group` | Sums, summaries, cleaning, groups |
| `prepare` | `Recipe`: from a table to a matrix, learned once |
| `linear`, `tree`, `boost`, `near` | Learners |
| `model`, `measure` | Training, answers, saving, scores |
| `chart`, `profile`, `report`, `page` | Pictures and pages |

## Waves

1. **Gaps**: limits on model files, matrices, joins and pivots; guarded CSV; tiny and huge numbers; k-d tree.
2. **Tables**: selection instead of sorting for medians, half the work for correlations, binary table files.
3. **Preparation and statistics**: windows, dates, recipe steps with out-of-fold target encoding, tests such as Welch's.
4. **Learners**: histogram boosting with missing values, lasso, elastic net, Huber, quantiles, class weights, calibration, margins, clusters, axes, odd rows.
5. **Search**: folds by group and time, tuning by halving, a contest of learners with a leaderboard.
6. **Explaining**: importance, partial dependence, drift with a page.
7. **Proof**: comparison with Python, fuzzing, documents.
