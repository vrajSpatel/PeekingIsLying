"""Fake experiments where the true effect is known."""

import numpy as np
import pandas as pd


def daily_z_stats(
    n_experiments: int,
    days: int = 28,
    users_per_day: int = 100,
    effect: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """Z statistic of each experiment at the end of each day, using all data so far.

    Every group gains `users_per_day` users a day. The metric is normal with sd 1, and
    `effect` is the true difference in means (0 gives an A/A test).
    """
    rng = np.random.default_rng(seed)
    shape = (n_experiments, days)
    n = users_per_day * np.arange(1, days + 1)

    def running_mean_and_variance(mean):
        # Daily totals of normal data can be drawn directly, without storing every user.
        total = rng.normal(mean * users_per_day, np.sqrt(users_per_day), shape)
        within = rng.chisquare(users_per_day - 1, shape)
        squares = (within + total**2 / users_per_day).cumsum(axis=1)
        total = total.cumsum(axis=1)
        return total / n, (squares - total**2 / n) / (n - 1)

    mean_c, var_c = running_mean_and_variance(0)
    mean_t, var_t = running_mean_and_variance(effect)
    return (mean_t - mean_c) / np.sqrt((var_c + var_t) / n)


SEGMENTS = pd.DataFrame(
    {
        "share": [0.35, 0.25, 0.40],
        "weekday_rides": [0.45, 0.08, 0.06],
        "weekend_rides": [0.15, 0.50, 0.10],
        "fare": [13.0, 18.0, 16.0],
    },
    index=["commuter", "weekend", "occasional"],
)


def ride_pricing_experiment(
    n_riders: int = 40_000,
    price_change: float = 0.05,
    ride_effect: float = -0.02,
    seed: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate 28 days before and 28 days during a price test.

    Returns one row per rider, and total rides per group per day. The treatment multiplies
    fares by `1 + price_change` and the ride rate by `1 + ride_effect`.
    """
    rng = np.random.default_rng(seed)
    segment = rng.choice(len(SEGMENTS), n_riders, p=SEGMENTS["share"])
    treated = rng.random(n_riders) < 0.5
    habit = rng.gamma(2.0, 0.5, n_riders)
    drift = rng.lognormal(-0.08, 0.4, n_riders)  # habits change between the two periods
    fare = SEGMENTS["fare"].to_numpy()[segment] * rng.lognormal(0, 0.25, n_riders)

    day = np.arange(56)
    weekend = day % 7 >= 5
    rate = np.where(
        weekend,
        SEGMENTS["weekend_rides"].to_numpy()[segment, None],
        SEGMENTS["weekday_rides"].to_numpy()[segment, None],
    )
    rate = rate * habit[:, None]
    rate[:, 28:] *= (drift * np.where(treated, 1 + ride_effect, 1))[:, None]
    rides = rng.poisson(rate)

    pre_rides, exp_rides = rides[:, :28].sum(axis=1), rides[:, 28:].sum(axis=1)
    new_fare = fare * np.where(treated, 1 + price_change, 1)
    group = np.where(treated, "treatment", "control")

    def revenue(count, mean_fare):
        # Sum of `count` gamma-distributed fares.
        return np.round(rng.gamma(4 * count, mean_fare / 4), 2)

    riders = pd.DataFrame(
        {
            "rider_id": np.arange(n_riders),
            "group": group,
            "segment": SEGMENTS.index.to_numpy()[segment],
            "pre_rides": pre_rides,
            "pre_revenue": revenue(pre_rides, fare),
            "rides": exp_rides,
            "revenue": revenue(exp_rides, new_fare),
        }
    )
    daily = pd.DataFrame(
        {
            "day": np.tile(day - 28, 2),
            "group": np.repeat(["control", "treatment"], 56),
            "rides_per_rider": np.concatenate(
                [rides[~treated].mean(axis=0), rides[treated].mean(axis=0)]
            ),
        }
    )
    return riders, daily
