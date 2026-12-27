# Peeking Is Lying

[![tests](https://github.com/vrajSpatel/PeekingIsLying/actions/workflows/tests.yml/badge.svg)](https://github.com/vrajSpatel/PeekingIsLying/actions/workflows/tests.yml)

Checking an A/B test every day and stopping at the first good result makes you wrong about 27% of the time instead of 5%. This project measures that with 10,000 simulated experiments, then builds the tools that fix it.

![False alarm rate climbing with daily checks](images/peeking.png)

## In plain words

Companies test changes by showing the old version to half of their users and the new version to the other half. This is called an A/B test. If the new version does better, they keep it.

Luck gets in the way. Flip two identical coins 100 times each and one of them will probably show more heads. Statistics gives a rule for deciding when a gap is too big to be luck, and the usual rule accepts being fooled 5% of the time.

That 5% only holds if you look at the result **once**. Most people check every morning and stop as soon as the numbers look good. That is like flipping the coins until one is ahead and then declaring it the better coin.

I built this project to show how bad the problem is and to practise fixing it properly. The fix lets you check every day, but asks for much stronger proof early on.

## Results

| Question | Answer |
| --- | --- |
| How often does daily peeking declare a fake winner? | 27.2% of the time |
| And with the sequential test, also checked daily? | 4.7% |
| How much earlier does the sequential test finish when the effect is real? | 21 days on average instead of 28 |
| How many fewer riders does a pricing test need with CUPED? | 51.9% fewer |

The peeking and pricing results come from simulated data, where the true answer is known and the methods can be checked against it. [METRICS.md](METRICS.md) lists every number and how to reproduce it.

## What's inside

**`abkit`**, a small Python library:

| Tool | What it answers |
| --- | --- |
| Power analysis | How many users do I need? |
| Sample ratio check | Did the 50/50 split really come out 50/50, or is there a bug? |
| Welch t-test, two-proportion z-test | Is the difference real? |
| Delta method, bootstrap | The same question for ratios such as revenue per ride |
| CUPED | Can I use past behaviour to get a clear answer with fewer users? |
| Sequential test (O'Brien-Fleming) | Can I check daily without fooling myself? |
| Holm, Benjamini-Hochberg | What if I look at several metrics? |

**Notebooks**, best read in order:

1. [Peeking](notebooks/01_peeking.ipynb): the problem and the fix
2. [Ride pricing](notebooks/02_ride_pricing.ipynb): a full analysis of a 5% fare increase, ending in a decision memo
3. [Power](notebooks/03_power.ipynb): what decides the size of a test
4. [Real data](notebooks/04_real_data.ipynb): an email campaign sent to 64,000 customers

**A Streamlit app** with a sample size calculator, CSV analysis, a sample ratio check and a peeking simulator.

## Run it

Needs Python 3.11 or newer.

```bash
git clone https://github.com/vrajSpatel/PeekingIsLying.git
cd PeekingIsLying
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[app,notebooks,dev]"

streamlit run app.py           # the app
pytest                         # the tests
python -m nbconvert --to notebook --execute --inplace notebooks/01_peeking.ipynb
```

The notebooks also open in VS Code or Jupyter.

## Using the library

```python
from abkit import cuped, obrien_fleming_bounds, sequential_test, srm_check, welch_ttest
from abkit.simulate import ride_pricing_experiment

riders, _ = ride_pricing_experiment(seed=2026)
control = riders[riders["group"] == "control"]
treatment = riders[riders["group"] == "treatment"]

srm_check([len(control), len(treatment)])  # warns if the split is broken

adjusted = cuped(
    control["revenue"], treatment["revenue"], control["pre_revenue"], treatment["pre_revenue"]
)
result = welch_ttest(adjusted.control, adjusted.treatment)
print(f"{result.lift:+.1%}, p = {result.p_value:.4f}")  # +3.2%, p = 0.0004

# Four planned looks. z = 2.2 beats the usual 1.96, but it is too early to stop.
bounds = obrien_fleming_bounds(4)
print(sequential_test([1.1, 2.2], bounds))  # reject=False
```

## How I know the statistics are right

The tests compare the results with scipy, statsmodels and published boundary tables. They also simulate thousands of experiments and check that false alarms stay near 5%, that planned power is reached, and that CUPED does not bias the result.

## What I'd add next

- Always-valid p-values (mSPRT), for tests with no planned end date
- Corrected effect estimates after an early stop, which tend to be too large
- CUPED with several covariates at once
