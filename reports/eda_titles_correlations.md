# Titles and Correlations

Source: `passengerdetails.csv`, computed by `analysis/eda.py`.

## Normalised titles

Titles are parsed from `Name`; `Mlle`/`Ms` map to `Miss`, `Mme` maps to `Mrs`, and all other uncommon or unparsable titles map to `Rare`.

| Title | Passengers | Survived | Survival rate |
| --- | --- | --- | --- |
| Mr | 517 | 81 | 15.67% |
| Miss | 185 | 130 | 70.27% |
| Mrs | 126 | 100 | 79.37% |
| Master | 40 | 23 | 57.50% |
| Rare | 23 | 8 | 34.78% |

The highest title survival rate is Mrs (79.37%, 100/126) and the lowest is Mr (15.67%, 81/517). Title is largely a refinement of sex and age (for example `Master` identifies boys).

## Correlations with survival

Pearson and Spearman correlations of numeric and engineered features with the binary `Survived` target. `Pclass` is treated as an ordinal number (1, 2, 3), so a negative correlation means lower-numbered (higher) classes are associated with survival.

| Feature | Pearson r | Spearman rho |
| --- | --- | --- |
| Pclass | -0.3385 | -0.3397 |
| Age | -0.0772 | -0.0526 |
| SibSp | -0.0353 | 0.0889 |
| Parch | 0.0816 | 0.1383 |
| Fare | 0.2573 | 0.3237 |
| FamilySize | 0.0166 | 0.1655 |
| FarePerPerson | 0.2216 | 0.2673 |
| IsAlone | -0.2034 | -0.2034 |

The strongest positive Pearson correlation is with `Fare` (r = 0.2573); the strongest negative correlation is with `Pclass` (r = -0.3385). Age correlations use the 714 passengers with a recorded age (pairwise complete); the other correlations use all 891 rows.
