# Age Bands and Family Size

Source: `passengerdetails.csv`, computed by `analysis/eda.py` (`FamilySize = SibSp + Parch + 1`, `IsAlone = 1` when `FamilySize == 1`).

## Age summary

- Passengers with recorded age: 714
- Passengers with missing age: 177
- Minimum age: 0.42
- Median age: 28.0
- Mean age: 29.7
- Maximum age: 80.0

### Survival by age band

| Age band | Passengers | Survived | Survival rate |
| --- | --- | --- | --- |
| 0-11 | 68 | 39 | 57.35% |
| 12-17 | 45 | 22 | 48.89% |
| 18-29 | 271 | 95 | 35.06% |
| 30-39 | 167 | 73 | 43.71% |
| 40-49 | 89 | 34 | 38.20% |
| 50-59 | 48 | 20 | 41.67% |
| 60+ | 26 | 7 | 26.92% |
| Missing | 177 | 52 | 29.38% |

Among passengers with recorded ages, the highest survival rate is in the 0-11 band (57.35%, 39/68) and the lowest is in the 60+ band (26.92%, 7/26). Missing ages are shown separately and are imputed with the training-fold median in models.

## Family size

| FamilySize | Passengers | Survived | Survival rate |
| --- | --- | --- | --- |
| 1 | 537 | 163 | 30.35% |
| 2 | 161 | 89 | 55.28% |
| 3 | 102 | 59 | 57.84% |
| 4 | 29 | 21 | 72.41% |
| 5 | 15 | 3 | 20.00% |
| 6 | 22 | 3 | 13.64% |
| 7 | 12 | 4 | 33.33% |
| 8 | 6 | 0 | 0.00% |
| 11 | 7 | 0 | 0.00% |

### Travelling alone

| IsAlone | Passengers | Survived | Survival rate |
| --- | --- | --- | --- |
| 0 | 354 | 179 | 50.56% |
| 1 | 537 | 163 | 30.35% |

Solo travellers (537 passengers) survived at 30.35% versus 50.56% for passengers with at least one family member on board. The largest family party has 11 members; 62 passengers were in families of five or more.
