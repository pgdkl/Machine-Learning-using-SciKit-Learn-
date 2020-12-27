# Roadmap

Ideas for evolving this student/early-career project further without losing its reproducibility or its responsible-ML framing. Nothing here is a promise of dates; items are ordered roughly by how naturally they follow from the current code.

## Near-term

### Packaging and install

- Add a build backend (setuptools or hatchling) and package discovery for `src/titanic` so `pip install -e .` works, `passengerdetails.csv` is declared as package data (or moved into the package with an explicit loader path), and a console entry point (e.g. `titanic = titanic.cli:main`) removes the need for `PYTHONPATH=src python -m titanic.cli`.
- Publish version metadata from one place (`pyproject.toml` reading `titanic.__version__` or vice versa) and test the installed package in a clean virtual environment.
- Decide how `DATA_PATH` resolves for wheel installs versus source checkouts (`importlib.resources`).

### CI workflow

- Add a GitHub Actions workflow running `pytest -q` on Python 3.10–3.12 (or current supported versions) with `requirements-dev.txt`, caching pip downloads.
- Include a job that validates the original notebook/CSV guard tests, checks that the CLI commands exit 0, and runs the analysis scripts into a temporary directory to confirm reports regenerate cleanly.
- Optional lint job (`ruff` or `flake8`) once a formatter/linter config is agreed in `CONTRIBUTING.md`.

### Notebook execution automation

- Add a small script (or `nbclient`/`papermill`-based target) that executes `notebooks/01_data_exploration.ipynb` and `notebooks/02_modeling_and_evaluation.ipynb` in a clean environment to catch broken imports or API drift, while still committing unexecuted reading copies.
- Add `nbformat.validate` checks for all three notebooks (the original guard test currently checks valid JSON, `nbformat == 4` and 50 cells; the new reading copies are not yet covered by tests).

## Modelling improvements

### Model calibration and threshold analysis

- Replace `SVC(probability=True)` with `CalibratedClassifierCV` (also resolves the scikit-learn 1.10 deprecation warning for the `probability` parameter) and compare Brier score / calibration curves before and after.
- Add calibration diagnostics for logistic regression, random forest and Naive Bayes.
- Provide threshold analysis: precision–recall curve, F1-optimal threshold chosen on training folds, and a CLI option to report predicted probability at the chosen threshold. This matters because 0.5 is an arbitrary default on an imbalanced target and the "best" threshold depends on whether missed survivors or false alarms are costlier.
- Consider class-weight variants (`class_weight="balanced"`) as an explicit, documented experiment rather than a hidden default.

### Fairness and bias audit

- Add a subgroup evaluation script (survival prediction rates, precision/recall/calibration by `Sex`, `Pclass`, age bands) with confidence intervals accounting for small group sizes.
- Document that `Sex` is a sensitive attribute whose historical predictive power reflects 1912 evacuation norms, and examine error disparities between groups without treating the model as suitable for modern decisions.
- Treat this strictly as an educational audit: small sample sizes (e.g. 314 women, 216 first-class passengers) limit what can be concluded, and no deployment decisions should follow.

### Fairness-aware documentation and "what-if" transparency

- In `predict` and example outputs, make clear that changing inputs produces a pattern-matching prediction for a hypothetical profile, not a causal counterfactual.
- Add plot/table generation for feature importances with grouped features and caveats about correlated features.

### Survival-rate API (educational)

- Add a clearly labelled Python API helper (e.g. `predict_survival_rate(passenger_or_frame, model_path=None)`) that returns a probability plus a plain-language caveat string, validates inputs with `prepare_passenger()`, and warns when the estimator's probabilities are uncalibrated (linear SVM returns `None`, raw RBF SVM/Naive Bayes are approximate).
- Optionally expose the same through a local-only `titanic serve`-style demo or small script documented as a historical, educational toy — never as a hosted risk-scoring service — with rate limiting, clear disclaimers, no logging of personal data and tests covering error paths.
- Document confidence/uncertainty honestly: for small test sets, report cross-validated spread rather than implying precise individual survival chances.

## Experimentation and tooling

### Experiment tracking

- Add a lightweight, file-based run log (JSON/CSV in `reports/` or a local directory) recording timestamp, git commit, Python/library versions, random seeds and metric summaries so reports can be traced to exact code states without a heavyweight service.
- Optionally allow an MLflow-style backend behind an optional dependency, keeping the base install offline and dependency-light.
- Compare repeated seeds / repeated stratified CV to quantify split uncertainty (e.g. mean ± std over several seeds) instead of relying on one split.

### More datasets and learning material

- Structure the package so additional small educational classification datasets (e.g. Iris, Breast Cancer Wisconsin) can reuse the evaluation/compare CLI without mixing them into the Titanic data module. Keep Titanic as the default and do not interpret other datasets with Titanic feature logic.
- Add short tutorial walkthroughs linking architecture, methodology and experiments for learners.
- Explore tree-based feature engineering ideas as documented ablations: cabin-deck / cabin-known indicators, ticket-group size, age bins and interaction terms, each evaluated with the same CV protocol and reported honestly if they do not help.

### Threshold-free comparison and statistical testing

- Add PR AUC and log-loss alongside accuracy/F1/ROC AUC, plus bootstrap confidence intervals for differences between the top models to avoid over-reading tiny gaps.
- Use `GridSearchCV` pipelines to tune and then refit the best configuration on all training rows for a final comparison, keeping test rows untouched until the last step.

## Documentation and maintenance

- Keep the docs in sync with generated reports; add a small check that report files and README numbers agree.
- Expand `docs/EXPERIMENTS.md` runtime notes as scripts grow, and consider a `make reports` target (or `scripts/run_analysis.sh`) for one-command regeneration.
- Revisit the scikit-learn minimum version and deprecation warnings each time dependencies are upgraded; adjust defaults only with regenerated reports and updated tests.
- Archive a tagged release (e.g. `v0.2.0`) bundling the package, reports and docs so the 2018–2020 evolution is easy to browse.

## Out of scope / non-goals

- Building a production or hosted service, or offering real-world survival or risk scores for people. The educational survival-rate API idea above must stay local, read-only, clearly labelled as historical and paired with caveats.
- Causal claims from observational 1912 data.
- Chasing accuracy above the realistic ~80–85% ceiling via test-set peeking, external data leakage or overfit ensembles.

## Related documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — current design this roadmap builds on
- [LIMITATIONS_AND_ETHICS.md](LIMITATIONS_AND_ETHICS.md) — constraints any change must respect
- [CONTRIBUTING.md](../CONTRIBUTING.md) — how to propose and test changes
- [CHANGELOG.md](CHANGELOG.md) — what has shipped so far
