# Embarkation and Fare

Source: `passengerdetails.csv`, computed by `analysis/eda.py`.

## Embarkation port

- Passengers with a recorded port: 889
- Passengers with a missing port: 2
- Largest port: S (72.28% of all passengers)

| Embarked | Passengers | Survived | Survival rate |
| --- | --- | --- | --- |
| S | 644 | 217 | 33.70% |
| C | 168 | 93 | 55.36% |
| Q | 77 | 30 | 38.96% |
| Missing | 2 | 2 | 100.00% |

Among recorded ports, C has the highest survival rate (55.36%) and S the lowest (33.70%). Port differences partly reflect passenger class: the class-by-port breakdown below shows first-class passengers dominate the Cherbourg group.

The 2 passengers with a missing port both survived (2/2, 100.00%).

### Survival by port and passenger class

| Embarked | Pclass | Passengers | Survived | Survival rate |
| --- | --- | --- | --- | --- |
| S | 1 | 127 | 74 | 58.27% |
| S | 2 | 164 | 76 | 46.34% |
| S | 3 | 353 | 67 | 18.98% |
| C | 1 | 85 | 59 | 69.41% |
| C | 2 | 17 | 9 | 52.94% |
| C | 3 | 66 | 25 | 37.88% |
| Q | 1 | 2 | 1 | 50.00% |
| Q | 2 | 3 | 2 | 66.67% |
| Q | 3 | 72 | 27 | 37.50% |
| Missing | 1 | 2 | 2 | 100.00% |

## Fare

- Passengers with a recorded fare: 891 (missing: 0)
- Minimum fare: £0.00
- Median fare: £14.45
- Mean fare: £32.20
- Maximum fare: £512.33
- Passengers with a zero fare: 15

### Fare by passenger class

| Pclass | Passengers | Min fare | Median fare | Mean fare | Max fare | Survival rate |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 216 | £0.00 | £60.29 | £84.15 | £512.33 | 62.96% |
| 2 | 184 | £0.00 | £14.25 | £20.66 | £73.50 | 47.28% |
| 3 | 491 | £0.00 | £8.05 | £13.68 | £69.55 | 24.24% |

Passengers who survived paid a median fare of £26.00 (mean £48.40) compared with £10.50 (mean £22.12) for passengers who died.

### Fare by outcome

| Survived | Passengers | Min fare | Median fare | Mean fare | Max fare |
| --- | --- | --- | --- | --- | --- |
| Died | 549 | £0.00 | £10.50 | £22.12 | £263.00 |
| Survived | 342 | £0.00 | £26.00 | £48.40 | £512.33 |

### Survival by fare band

| Fare band (£) | Passengers | Survived | Survival rate |
| --- | --- | --- | --- |
| 0-9.99 | 336 | 67 | 19.94% |
| 10-24.99 | 221 | 93 | 42.08% |
| 25-49.99 | 173 | 73 | 42.20% |
| 50-99.99 | 108 | 70 | 64.81% |
| 100+ | 53 | 39 | 73.58% |
