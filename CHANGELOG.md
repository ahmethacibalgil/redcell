# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before `1.0.0` any version may break compatibility.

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
