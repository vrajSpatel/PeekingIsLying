# Metrics

Measured on 2026-12-27. All random seeds are fixed. To reproduce a row, run its notebook:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/<name>.ipynb
```

| Metric | Value | Source |
| --- | --- | --- |
| Simulated A/A experiments | 10,000 | `01_peeking` |
| False positive rate, one look on day 28 | 4.60% | `01_peeking` |
| False positive rate, 28 daily looks at p < 0.05 | 27.16% | `01_peeking` |
| False positive rate, 28 daily looks, sequential test | 4.66% | `01_peeking` |
| Power, one look | 80.1% | `01_peeking` |
| Power, sequential test with daily looks | 78.4% | `01_peeking` |
| Average length of a sequential test with a real effect | 21.0 of 28 days | `01_peeking` |
| CUPED variance reduction, revenue per rider (simulated) | 51.9% | `02_ride_pricing` |
| CUPED variance reduction, rides per rider (simulated) | 56.8% | `02_ride_pricing` |
| Experiments that found the real increase, plain / CUPED | 59% / 88% of 200 | `02_ride_pricing` |
| Riders per group to detect a 3% revenue lift, plain | 22,610 | `03_power` |
| Riders per group to detect a 3% revenue lift, CUPED | 10,866 (51.9% fewer) | `03_power` |
| CUPED variance reduction on the real email data | 0.04% | `04_real_data` |
| Tests | 35 | `pytest` |
