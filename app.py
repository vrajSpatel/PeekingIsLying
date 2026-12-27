import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm

from abkit import (
    cuped,
    mde_mean,
    mde_proportion,
    obrien_fleming_bounds,
    sample_size_mean,
    sample_size_proportion,
    srm_check,
    two_proportion_ztest,
    welch_ttest,
)
from abkit.simulate import daily_z_stats, ride_pricing_experiment

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#888888"

st.set_page_config(page_title="Peeking Is Lying", layout="centered")
st.title("Peeking Is Lying")
st.write("Plan an A/B test, check that it ran properly, and read the result.")


def show_srm(counts, expected=None):
    # The page shows its own message, so the library warning is not needed here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = srm_check(counts, expected)
    if result.mismatch:
        st.error(
            f"Sample ratio mismatch (p = {result.p_value:.2g}). The groups are not the size you "
            "planned. Find the cause before reading any results."
        )
    else:
        st.success(f"Group sizes match the plan (p = {result.p_value:.2f}).")


def sample_size_tab():
    kind = st.radio("Metric", ["Conversion rate", "Average (such as revenue)"], horizontal=True)
    goal = st.radio("I want to know", ["Users needed", "Smallest detectable lift"], horizontal=True)
    left, right = st.columns(2)
    alpha = left.select_slider("False alarm rate", [0.01, 0.05, 0.10], 0.05)
    power = right.select_slider("Power", [0.7, 0.8, 0.9, 0.95], 0.8)

    is_rate = kind == "Conversion rate"
    if is_rate:
        base = left.number_input("Current rate (%)", 0.1, 99.0, 10.0) / 100
    else:
        base = left.number_input("Current average", min_value=0.01, value=87.0)
        sd = right.number_input("Standard deviation", min_value=0.01, value=99.0)

    if goal == "Users needed":
        lift = left.number_input("Lift to detect (%)", 0.1, 100.0, 5.0) / 100
        if is_rate and base * (1 + lift) >= 1:
            st.error("That lift would push the rate past 100%.")
            return
        n = (
            sample_size_proportion(base, base * lift, alpha, power)
            if is_rate
            else sample_size_mean(base * lift, sd, alpha, power)
        )
        st.metric("Users per group", f"{n:,}")
        return

    n = left.number_input("Users per group", min_value=10, value=10_000, step=1000)
    try:
        mde = mde_proportion(n, base, alpha, power) if is_rate else mde_mean(n, sd, alpha, power)
    except ValueError:
        st.error("That is too few users to detect any increase.")
        return
    st.metric("Smallest detectable lift", f"{mde / base:.1%}")


@st.cache_data
def example_data():
    return ride_pricing_experiment(seed=2026)[0]


def analyze_tab():
    st.write("Upload a CSV with one row per user, or use the ride pricing example.")
    upload = st.file_uploader("Experiment results", type="csv")
    try:
        data = example_data() if upload is None else pd.read_csv(upload)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        st.error("This file could not be read as a CSV.")
        return
    st.dataframe(data.head(), hide_index=True)

    group_columns = [c for c in data.columns if data[c].nunique() == 2]
    numeric = [c for c in data.select_dtypes(["number", "bool"]).columns]
    if not group_columns or not numeric:
        st.error("The file needs a column with exactly two groups and a numeric metric.")
        return

    left, right = st.columns(2)
    group = left.selectbox("Group column", group_columns)
    control_name = right.selectbox("Which group is control?", sorted(data[group].dropna().unique()))
    metrics = [c for c in numeric if c != group]
    if not metrics:
        st.error("The file needs a numeric metric besides the group column.")
        return
    default = metrics.index("revenue") if "revenue" in metrics else 0
    metric = left.selectbox("Metric", metrics, index=default)
    pre = right.selectbox(
        "Same metric before the test (for CUPED)",
        ["None"] + [c for c in metrics if c != metric],
        help="Only use a column measured before the experiment started.",
    )

    used = data[[group, metric] + ([] if pre == "None" else [pre])].dropna()
    if len(used) < len(data):
        st.warning(f"{len(data) - len(used):,} rows with missing values were left out.")
    in_control = used[group] == control_name
    control, treatment = used[in_control], used[~in_control]
    if min(len(control), len(treatment)) < 2 or used[metric].nunique() < 2:
        st.error("Each group needs at least two users, and the metric has to vary.")
        return

    st.caption("The group size check assumes a 50/50 split.")
    show_srm([len(control), len(treatment)])

    c, t = control[metric].astype(float), treatment[metric].astype(float)
    if pre != "None":
        if used[pre].nunique() < 2:
            st.error("The pre-experiment column has the same value for everyone.")
            return
        adjusted = cuped(c, t, control[pre], treatment[pre])
        result = welch_ttest(adjusted.control, adjusted.treatment)
        st.info(
            f"CUPED removed {adjusted.variance_reduction:.0%} of the variance, "
            f"like having {adjusted.sample_size_gain:.1f}x the users."
        )
    elif set(used[metric].unique()) <= {0, 1}:
        result = two_proportion_ztest(int(c.sum()), len(c), int(t.sum()), len(t))
    else:
        result = welch_ttest(c, t)

    a, b, d = st.columns(3)
    a.metric("Control", f"{result.control:,.4g}")
    b.metric("Treatment", f"{result.treatment:,.4g}")
    d.metric("p-value", f"{result.p_value:.4f}")
    st.write(
        f"Difference: **{result.diff:+,.4g}**, "
        f"95% interval {result.ci_low:+,.4g} to {result.ci_high:+,.4g}"
    )
    st.caption("Valid if you look once, at the sample size you planned.")


def srm_tab():
    left, right = st.columns(2)
    control = left.number_input("Users in control", min_value=0, value=52_000)
    treatment = right.number_input("Users in treatment", min_value=0, value=48_000)
    share = st.slider("Planned share in control (%)", 1, 99, 50)
    if control + treatment == 0:
        st.error("Enter at least one user.")
        return
    show_srm([control, treatment], [share, 100 - share])


@st.cache_data
def simulated_z(days):
    return np.abs(daily_z_stats(5000, days=days, seed=1))


def peeking_tab():
    st.write(
        "5,000 simulated tests where both groups are identical. Every winner is a false alarm."
    )
    days = st.slider("Test length (days)", 7, 56, 28)
    every = st.slider("Check every ... days", 1, days, 1)
    looks = np.arange(every, days + 1, every)
    if looks[-1] != days:
        looks = np.append(looks, days)

    z = simulated_z(days)[:, looks - 1]
    peeking = np.maximum.accumulate(z >= norm.ppf(0.975), axis=1).mean(axis=0)
    bounds = obrien_fleming_bounds(looks / days)
    sequential = np.maximum.accumulate(z >= bounds, axis=1).mean(axis=0)

    left, middle, right = st.columns(3)
    left.metric("Looks", len(looks))
    middle.metric("False alarms, p < 0.05", f"{peeking[-1]:.1%}")
    right.metric("False alarms, sequential", f"{sequential[-1]:.1%}")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(looks, peeking * 100, color=ORANGE, marker="o", markersize=4, label="Stop at p < 0.05")
    ax.plot(looks, sequential * 100, color=BLUE, marker="o", markersize=4, label="Sequential test")
    ax.axhline(5, color=GRAY, linestyle="--", linewidth=1)
    ax.set(xlabel="Day", ylabel="False alarms so far (%)", xlim=(0, days + 1), ylim=(0, None))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    st.pyplot(fig)
    plt.close(fig)


tabs = st.tabs(["Sample size", "Analyze results", "Sample ratio check", "Peeking simulator"])
for tab, render in zip(tabs, [sample_size_tab, analyze_tab, srm_tab, peeking_tab], strict=True):
    with tab:
        render()
