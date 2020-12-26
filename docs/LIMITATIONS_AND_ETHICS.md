# Limitations and Ethics

This project exists to practise and demonstrate a clean scikit-learn workflow on a famous small dataset. This page records what the data and models can and cannot tell us, and how to use the results responsibly.

## Educational use only

All code, models, reports and predictions in this repository are for **learning and demonstration**. They must **not** be used for real-world risk assessment, insurance, medical decisions, safety planning, credit, eligibility or any decision about people. The models predict a historical outcome from 1912; they have no validated meaning for any living person or modern situation. Nothing here is medical, legal or financial advice.

## Small historical dataset

- **891 passengers, 12 columns, 342 survivors (38.38%).** This is a subset of the people aboard: crew are absent, and the rows are not a complete passenger manifest. Conclusions drawn from 891 rows carry wide statistical uncertainty.
- With a 179-row held-out test set, a single passenger changing classification moves accuracy by about 0.56 percentage points. Differences of a few thousandths between models in `reports/model_comparison.md` are within noise and should not be over-interpreted.
- **Missing data is substantial in two fields:** `Age` is missing for 177 passengers (19.87%) and `Cabin` for 687 (77.10%); `Embarked` misses 2 (0.22%).
- **Missingness is not random.** Age is missing for 136 of 177 third-class passengers versus 30 first-class and 11 second-class passengers; Cabin is missing for 479 of 491 third-class passengers. Median/mode imputation replaces these unknowns with "typical" values and does not represent the uncertainty, which can bias both descriptions and model behaviour.

## Accuracy ceiling and why ~80–85% is expected

Models on this dataset land around **80–85% accuracy** (see the generated reports for exact figures). That ceiling is not a bug in the pipeline; it reflects real limits:

1. **Label noise and irreducible uncertainty.** Survival depended on many factors not recorded here — exact position on the ship, lifeboat availability at that spot, timing, individual decisions, rescue circumstances, luck. A handful of passenger-level columns cannot recover that.
2. **Unobserved confounders.** `Ticket`, `Cabin` and `Name` are mostly reduced to title/family counts; group identities, companions, crew roles and deck locations are missing or coarsely represented.
3. **Coarse features.** `Pclass`, `Sex`, `Embarked`, `Title`, `IsAlone` are only a few categories each; `Age` and `Fare` have imputation and sharing issues (`FarePerPerson` is an approximation for group bookings).
4. **Simple, low-variance models.** With 891 rows, heavy models overfit quickly. Default depths/leaf sizes and plain regularisation keep variance low, and the spread across very different classifiers is small (a few points of accuracy).
5. **Evaluation optimism.** The split, features and model families have been explored repeatedly by the authors, so the held-out test score is somewhat optimistic as an estimate of "unseen" performance; cross-validation helps but does not eliminate this.

Expecting 95%+ accuracy on this data would require leakage or overfitting to the test split — a red flag, not an achievement.

## No causal claims

The dataset is **observational**: nobody assigned passengers to classes, sexes or fares. Models, coefficients, permutation importances and EDA group comparisons describe **associations**, not effects of interventions.

- The pattern that women and children had higher survival rates reflects the era's evacuation norms and decisions ("women and children first"), **confounded with class, cabin location, deck access and timing**. Saying "being female increases survival by X" causally, or "paying more caused survival", is not supported.
- `Pclass` and `Fare` encode wealth, accommodation location and access to the boat deck, not a biological mechanism. `Title` encodes marital status, age and social role.
- Changing a hypothetical passenger's `Sex` or `Pclass` in `predict` produces what a pattern-matching model outputs for a different profile; it does **not** estimate what would have happened to a real person.
- Coefficients from logistic regression or importances from tree models can be unstable under correlated features (e.g. `Fare`, `Pclass`, `FarePerPerson`, `FamilySize`) and should be read as "the model uses this signal", not as real-world importance.

## Fairness, representation and responsible framing

- **Sensitive attributes.** `Sex` is an explicit feature and is strongly predictive in this historical data. That is appropriate for studying a 1912 disaster record in an educational setting; it would be inappropriate to use sex as a basis for decisions about people today. A modern risk model would require a fairness and legal review far beyond this project.
- **Representation.** The dataset covers only passengers on one voyage and under-records some groups (e.g. crew, many third-class passengers, nationalities outside the common recording categories). Models inherit these gaps.
- **Descriptive EDA.** The 2018 notebook's phrasing about "what sort of people were likely to survive" describes historical patterns. Read all survival-by-group tables as historical description shaped by class and evacuation practice, not as character judgements or universal rules.
- **"Women and children first" is context, not a law.** It was an imperfect norm applied unevenly across classes and stages of the evacuation. Survival was also shaped by deck position, information, crowding, age, health and pure chance.

## Data provenance and citation

- `passengerdetails.csv` is a widely circulated **public educational copy** of the 891-passenger Titanic training subset. The original 2018 repository included no licence file; **verify the original source terms before redistributing** the data. See [NOTICE](../NOTICE) for the full credit and licensing caveats.
- If you cite this project, credit the original 2018 coursework by **Prasanga Dhakal** (CS2500 project, `CS2500Project.ipynb`) alongside the current package. For the underlying data, cite the upstream Titanic dataset source you obtained it from (for example the Kaggle "Titanic: Machine Learning from Disaster" competition) rather than this repository alone.
- Generated reports under `reports/` are derivative analyses of the dataset and inherit its provenance and limitations.

## Practical checklist for readers and contributors

- Quote metrics with their split context (test split size, CV folds, seed) and prefer ranges over single run decimals.
- Never tune on the test set; never present test metrics after using the test set for model selection as unbiased.
- Do not add real people's data or try to identify individuals from `Name`/`Ticket`; treat the historical names respectfully.
- Keep disclaimers intact when reusing outputs, slides or posts: educational historical dataset, no real-world risk decisions, no causal claims.
- If you extend the project (new features, models, fairness audit, calibration), document assumptions and rerun the tests and reports as described in [ROADMAP.md](ROADMAP.md) and [CONTRIBUTING.md](../CONTRIBUTING.md).

## Related documentation

- [DATA_DICTIONARY.md](DATA_DICTIONARY.md) — columns, missingness and quirks
- [EVALUATION.md](EVALUATION.md) — how to read metrics on the imbalanced target
- [METHODOLOGY.md](METHODOLOGY.md) — split, CV and tuning protocol
- [NOTICE](../NOTICE) — credits and third-party licences
