# Survival by Passenger Class

Source: `passengerdetails.csv`, computed by `analysis/eda.py`.

| Pclass | Passengers | Survived | Survival rate |
| --- | --- | --- | --- |
| 1.0 | 216 | 136 | 62.96% |
| 2.0 | 184 | 87 | 47.28% |
| 3.0 | 491 | 119 | 24.24% |

First-class passengers survived at 62.96% (136 of 216) compared with 24.24% (119 of 491) in third class, a gap of 38.72 percentage points. Survival falls monotonically as passenger class decreases.

## Survival by class and sex

The female survival advantage holds within every passenger class, but its size shrinks in third class.

| Pclass | Sex | Passengers | Survived | Survival rate |
| --- | --- | --- | --- | --- |
| 1 | female | 94 | 91 | 96.81% |
| 1 | male | 122 | 45 | 36.89% |
| 2 | female | 76 | 70 | 92.11% |
| 2 | male | 108 | 17 | 15.74% |
| 3 | female | 144 | 72 | 50.00% |
| 3 | male | 347 | 47 | 13.54% |
