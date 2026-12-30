# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before `1.0.0` any version may break compatibility.

## [0.3.0] - 2026-12-30

### Added
- `Chart.digits` sets how exactly a chart writes its numbers: `.Usual`, `.Count(6)` or `.All`. `profile_with`, `insight_with`, `exam_with`, `amount_exam_with` and `html_with` do the same for pages and tables.

### Changed
- Charts and pages have a look of their own. Red marks what to see first, groups differ in shape as well as in color, lines name their highest, lowest and last value, and histograms mark the median.
- Labels on charts and summaries on pages are shorter: `145K` instead of `144.773K`. `.digits(.Count(6))` brings the old length back.
- `Exam` and `AmountExam` have a new field `digits`, with a default.

## [0.2.0] - 2026-12-30

### Added
- `choose` finds columns without use: constant, repeated, too alike, or no help to a model.
- `join_here` joins without a copy of the first table.
- `find_clusters_wide` finds the same clusters on all cores.
- `drift` compares new rows with those a model was trained on: an index, a test and plain sentences per column, and a page. It also works on two tables.
- `importance`, `partial`, `credit` (Shapley values) and `insight` tell what a model relies on. `Board.html` and `Clusters.chart` show a search and clusters.
- `automl` tries several learners and options and gives the best model, or a few joined. `tune` does the same for ways of your own, `vary` draws them. Both have a `_wide` form for all cores with the same result.
- `Folds`: tests by group or in the order of time, for `cross_check_by`, `tune` and `automl`. `measure` scores by surprise, area, F1 or misses.
- `calibrate` makes chances come true as often as they say. `learn_margins` and `train_with_margins` give `intervals` for amounts and `likely` classes that hold in a promised share of cases.
- `find_clusters`, `find_axes` and `find_odd` for rows without a target.
- `Binned`: boosted trees on up to 255 bins per feature, with gaps as they are, sampling, `l1`, `l2` and stopping early. The same model on one core and on all.
- `Lasso` (with elastic net), `Huber` and `Quantile` lines, and `Training.is_balanced` for rare classes.
- Windows: `rolling`, `running`, `smooth`, `lag`, `lead`, `change`, `growth`, `rank` and `group_value`, each within groups if wanted.
- `dates`, `days_between` and `circle` make numbers out of dates and times.
- `welch`, `mann_whitney`, `chi_square`, `anova` and `kolmogorov` tell whether groups differ, `mean_range` and `difference_range` by how much.
- `Training.steps` prepares single columns further: target means that do not leak, shares, orders, TF-IDF and hashed words, bends, logs, ranks, clips, powers, products, robust scales and gaps. Models with steps are saved as format 2.
- `fill_near` fills gaps from the most similar rows.
- `write_table` and `read_table`: a table file that keeps kinds and numbers exactly and opens many times faster than CSV.
- `read_csv_wide` and `parse_csv_wide`: reading on all cores.
- `csv_with` and `write_csv_with`: another delimiter, and texts that cannot run as formulas.
- `open_model_with` and `read_model_with`: a limit on the size of a model file, 256 MB by default.
- `TooLarge` for matrices, joins and pivots that would not fit in memory.

### Changed
- Nearly everything is faster, from reading to the answers of a forest. See the README.
- Nearest neighbors are found with a tree instead of a look at every row.
- Means keep small numbers beside large ones, so results can differ from `0.1.0` in the last digits.
- A feature without a single value is left out when `features` is empty, and `cross_check` leaves out rows without an answer.

### Fixed
- Tiny numbers such as `1e-200` no longer count as constant.
- Text after the time of a date, such as `06:30:00 PM`, makes the cell a misfit instead of being passed over.
- Saved trees that miss a field, name an unknown one or share a branch are refused.

## [0.1.0] - 2026-12-30

### Added
- Tables: CSV reading and writing (`texts` keeps codes as written), summaries, warnings, cleaning, grouping, joins, pivots.
- Charts as SVG: histogram, scatter, lines, bars, boxes, correlation map, and a profile page.
- Models: ridge and logistic regression, nearest neighbors, decision tree, random forest (on all cores with `train_wide`), gradient boosting, with preparation learned from the training rows only.
- Measures: confusion matrix, precision, recall, F1, ROC, cross-checks, and HTML reports for classes and for amounts that lead back to the tested rows.
- An example that joins a model with rules in CEL.
- `Error.message`, a sentence for every error.
- Tests with hostile files and texts, and benchmarks at three sizes.
- Models saved as JSON and checked when opened.
