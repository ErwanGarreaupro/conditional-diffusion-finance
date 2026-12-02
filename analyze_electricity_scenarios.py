import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# ======================================================
# CONFIGURATION
# ======================================================

BASE_DIR = Path(__file__).resolve().parent

REAL_PRICES_FILE = BASE_DIR / "france_day_ahead_daily.csv"

DIAGNOSTICS_FILE = (
    BASE_DIR / "electricity_dynamic_diagnostics_2025.csv"
)

OUTPUT_DIR = BASE_DIR / "backtest_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

YEAR = 2025
ROLLING_WINDOW = 30
WEEKLY_ROLLING_WINDOW = 4

MODELS = {
    "M0": {
        "name": "Single diffusion",
        "file": "electricity_backtest_2025.csv",
        "color": "navy"
    },
    "M1": {
        "name": "Constant regime mixture",
        "file": "electricity_regime_backtest_2025.csv",
        "color": "darkorange"
    },
    "M2": {
        "name": "Dynamic regime mixture",
        "file": "electricity_dynamic_backtest_2025.csv",
        "color": "darkgreen"
    }
}

# ======================================================
# LOAD REAL PRICES
# ======================================================

real_df = pd.read_csv(REAL_PRICES_FILE)

real_df["Date"] = pd.to_datetime(real_df["Date"])

real_df["Price"] = pd.to_numeric(
    real_df["Price"],
    errors="raise"
)

if real_df["Date"].duplicated().any():
    raise ValueError("Duplicate dates in real price data")

real_prices = real_df.set_index("Date")["Price"].sort_index()

if not np.isfinite(real_prices.to_numpy()).all():
    raise ValueError("Invalid real prices")

# ======================================================
# CRPS
# ======================================================

def compute_crps(scenarios, actual):

    n = scenarios.shape[0]

    sorted_scenarios = np.sort(
        scenarios,
        axis=0
    )

    weights = (
        2 * np.arange(1, n + 1) - n - 1
    )

    first_term = np.mean(
        np.abs(scenarios - actual),
        axis=0
    )

    second_term = np.sum(
        weights[:, None] * sorted_scenarios,
        axis=0
    ) / n**2

    return first_term - second_term


# ======================================================
# ENERGY SCORE
# ======================================================

def compute_energy_score(scenarios, actual):

    n = scenarios.shape[0]

    first_term = np.linalg.norm(
        scenarios - actual,
        axis=1
    ).mean()

    squared_norms = np.sum(
        scenarios**2,
        axis=1
    )

    squared_distances = (
        squared_norms[:, None]
        + squared_norms[None, :]
        - 2 * scenarios @ scenarios.T
    )

    distances = np.sqrt(
        np.maximum(squared_distances, 0.0)
    )

    np.fill_diagonal(distances, 0.0)

    second_term = distances.sum() / (2 * n**2)

    return first_term - second_term


# ======================================================
# ANALYZE ONE MODEL
# ======================================================

def analyze_model(model_id, config):

    scenarios_file = BASE_DIR / config["file"]

    if not scenarios_file.exists():
        raise FileNotFoundError(scenarios_file)

    scenarios_df = pd.read_csv(scenarios_file)

    scenarios_df["PredictionDate"] = pd.to_datetime(
        scenarios_df["PredictionDate"]
    )

    day_columns = sorted(
        [
            col for col in scenarios_df.columns
            if col.startswith("Day_")
        ],
        key=lambda col: int(col.split("_")[1])
    )

    horizon = len(day_columns)

    if horizon < 3:
        raise ValueError("Invalid forecast horizon")

    if day_columns != [
        f"Day_{i}" for i in range(1, horizon + 1)
    ]:
        raise ValueError("Invalid forecast horizon columns")

    records = []
    weekly_records = []

    # ==================================================
    # WEEKLY FORECAST ANALYSIS
    # ==================================================

    for prediction_date, group in scenarios_df.groupby(
        "PredictionDate",
        sort=True
    ):

        if prediction_date.year != YEAR:
            continue

        scenarios = group[day_columns].to_numpy(
            dtype=float
        )

        if (
            scenarios.shape[0] < 2
            or not np.isfinite(scenarios).all()
        ):
            raise ValueError(
                f"Invalid scenarios for {prediction_date}"
            )

        forecast_dates = pd.date_range(
            start=prediction_date,
            periods=horizon,
            freq="D"
        )

        observed = real_prices.reindex(forecast_dates)

        if observed.isna().any():
            raise ValueError(
                f"Missing real prices for {prediction_date}"
            )

        actual = observed.to_numpy(dtype=float)

        simulated_mean = scenarios.mean(axis=0)

        simulated_std = scenarios.std(
            axis=0,
            ddof=1
        )

        q05 = np.quantile(
            scenarios,
            0.05,
            axis=0
        )

        q95 = np.quantile(
            scenarios,
            0.95,
            axis=0
        )

        # ==============================================
        # VOLATILITY
        # ==============================================

        real_weekly_volatility = np.std(
            np.diff(actual),
            ddof=1
        )

        mean_weekly_volatility = np.std(
            np.diff(simulated_mean),
            ddof=1
        )

        scenario_weekly_volatilities = np.std(
            np.diff(scenarios, axis=1),
            axis=1,
            ddof=1
        )

        # ==============================================
        # PROBABILISTIC SCORES
        # ==============================================

        crps = compute_crps(
            scenarios,
            actual
        )

        energy_score = compute_energy_score(
            scenarios,
            actual
        )

        weekly_records.append({
            "PredictionDate": prediction_date,
            "RealWeeklyVolatility": real_weekly_volatility,
            "MeanWeeklyVolatility": mean_weekly_volatility,
            "ScenarioWeeklyVolatility":
                scenario_weekly_volatilities.mean(),
            "EnergyScore": energy_score
        })

        # ==============================================
        # DAILY RESULTS
        # ==============================================

        for h, date in enumerate(forecast_dates):

            records.append({
                "Date": date,
                "PredictionDate": prediction_date,
                "Horizon": h + 1,
                "RealPrice": actual[h],
                "SimulatedMean": simulated_mean[h],
                "SimulatedStd": simulated_std[h],
                "Q05": q05[h],
                "Q95": q95[h],
                "CRPS": crps[h]
            })

    if not records:
        raise ValueError(f"No forecasts found for {model_id}")

    results = (
        pd.DataFrame(records)
        .sort_values("Date")
        .reset_index(drop=True)
    )

    weekly = (
        pd.DataFrame(weekly_records)
        .sort_values("PredictionDate")
        .reset_index(drop=True)
    )

    if results["Date"].duplicated().any():
        raise ValueError("Overlapping forecast dates")

    if len(results) < ROLLING_WINDOW + 1:
        raise ValueError("Not enough observations")

    if not results["Date"].diff().dropna().eq(
        pd.Timedelta(days=1)
    ).all():
        raise ValueError("Non-contiguous forecast dates")

    # ==================================================
    # DAILY VARIATIONS
    # ==================================================

    results["RealVariation"] = (
        results["RealPrice"].diff()
    )

    results["SimulatedVariation"] = (
        results["SimulatedMean"].diff()
    )

    # ==================================================
    # ROLLING CORRELATIONS
    # ==================================================

    results["RollingPriceCorrelation"] = (
        results["RealPrice"]
        .rolling(ROLLING_WINDOW)
        .corr(results["SimulatedMean"])
    )

    results["RollingVariationCorrelation"] = (
        results["RealVariation"]
        .rolling(ROLLING_WINDOW)
        .corr(results["SimulatedVariation"])
    )

    # ==================================================
    # ROLLING VOLATILITY
    # ==================================================

    results["RollingRealVolatility"] = (
        results["RealVariation"]
        .rolling(ROLLING_WINDOW)
        .std()
    )

    results["RollingMeanVolatility"] = (
        results["SimulatedVariation"]
        .rolling(ROLLING_WINDOW)
        .std()
    )

    weekly["RollingRealScenarioVolatility"] = (
        weekly["RealWeeklyVolatility"]
        .rolling(WEEKLY_ROLLING_WINDOW)
        .mean()
    )

    weekly["RollingScenarioVolatility"] = (
        weekly["ScenarioWeeklyVolatility"]
        .rolling(WEEKLY_ROLLING_WINDOW)
        .mean()
    )

    weekly["RollingScenarioVolatilityRatio"] = (
        weekly["RollingScenarioVolatility"]
        / weekly["RollingRealScenarioVolatility"]
        .replace(0, np.nan)
    )

    results = results.merge(
        weekly[
            [
                "PredictionDate",
                "RollingScenarioVolatility",
                "RollingScenarioVolatilityRatio"
            ]
        ],
        on="PredictionDate",
        how="left",
        validate="many_to_one"
    )

    # ==================================================
    # COVERAGE
    # ==================================================

    results["Covered90"] = (
        (results["RealPrice"] >= results["Q05"])
        & (results["RealPrice"] <= results["Q95"])
    )

    results["RollingCoverage90"] = (
        results["Covered90"]
        .rolling(ROLLING_WINDOW)
        .mean()
    )

    results["RollingCRPS"] = (
        results["CRPS"]
        .rolling(ROLLING_WINDOW)
        .mean()
    )

    # ==================================================
    # GLOBAL METRICS
    # ==================================================

    real = results["RealPrice"].to_numpy(dtype=float)

    simulated = results["SimulatedMean"].to_numpy(
        dtype=float
    )

    real_volatility = np.std(
        np.diff(real),
        ddof=1
    )

    mean_volatility = np.std(
        np.diff(simulated),
        ddof=1
    )

    average_real_weekly_volatility = (
        weekly["RealWeeklyVolatility"].mean()
    )

    average_scenario_volatility = (
        weekly["ScenarioWeeklyVolatility"].mean()
    )

    metrics = {
        "Model": model_id,

        "Name": config["name"],

        "EvaluatedDays": len(results),

        "ForecastWeeks": len(weekly),

        "PriceCorrelation":
            np.corrcoef(real, simulated)[0, 1],

        "VariationCorrelation":
            np.corrcoef(
                np.diff(real),
                np.diff(simulated)
            )[0, 1],

        "RealVolatility":
            real_volatility,

        "MeanForecastVolatility":
            mean_volatility,

        "MeanVolatilityRatio":
            mean_volatility / real_volatility
            if real_volatility > 0 else np.nan,

        "RealWeeklyVolatility":
            average_real_weekly_volatility,

        "ScenarioVolatility":
            average_scenario_volatility,

        "ScenarioVolatilityRatio":
            average_scenario_volatility
            / average_real_weekly_volatility
            if average_real_weekly_volatility > 0
            else np.nan,

        "PredictiveStd":
            results["SimulatedStd"].mean(),

        "MAE":
            np.mean(np.abs(simulated - real)),

        "RMSE":
            np.sqrt(np.mean((simulated - real)**2)),

        "Bias":
            np.mean(simulated - real),

        "Coverage90":
            results["Covered90"].mean(),

        "IntervalWidth90":
            (results["Q95"] - results["Q05"]).mean(),

        "CRPS":
            results["CRPS"].mean(),

        "EnergyScore":
            weekly["EnergyScore"].mean()
    }

    return results, weekly, metrics


# ======================================================
# ANALYZE ALL MODELS
# ======================================================

all_results = {}
all_weekly = {}
all_metrics = []

for model_id, config in MODELS.items():

    print(f"\nAnalyzing {model_id}: {config['name']}")

    results, weekly, metrics = analyze_model(
        model_id,
        config
    )

    all_results[model_id] = results
    all_weekly[model_id] = weekly
    all_metrics.append(metrics)

    results.to_csv(
        OUTPUT_DIR / f"{model_id}_daily_results.csv",
        index=False
    )

    weekly.to_csv(
        OUTPUT_DIR / f"{model_id}_weekly_results.csv",
        index=False
    )

# ======================================================
# CHECK IDENTICAL EVALUATION PERIODS
# ======================================================

reference = all_results["M0"]

for model_id, results in all_results.items():

    if not results["Date"].equals(reference["Date"]):
        raise ValueError(
            f"Different evaluation dates for {model_id}"
        )

    if not results["PredictionDate"].equals(
        reference["PredictionDate"]
    ):
        raise ValueError(
            f"Different forecast origins for {model_id}"
        )

    if not results["Horizon"].equals(reference["Horizon"]):
        raise ValueError(
            f"Different forecast horizons for {model_id}"
        )

# ======================================================
# GLOBAL COMPARISON TABLE
# ======================================================

metrics_df = pd.DataFrame(all_metrics).set_index("Model")

metrics_df.to_csv(
    OUTPUT_DIR / "model_comparison_2025.csv"
)

print("\n========== GLOBAL MODEL COMPARISON ==========\n")

display_metrics = metrics_df.drop(
    columns=["Name"]
).T

print(
    display_metrics.to_string(
        float_format=lambda x: f"{x:.4f}"
    )
)

# ======================================================
# IMPROVEMENT RELATIVE TO M0
# ======================================================

print("\n========== IMPROVEMENT RELATIVE TO M0 ==========")

for model_id in ["M1", "M2"]:

    print(f"\n{model_id} - {MODELS[model_id]['name']}")

    for metric in [
        "MAE",
        "RMSE",
        "CRPS",
        "EnergyScore"
    ]:

        baseline = metrics_df.loc["M0", metric]
        value = metrics_df.loc[model_id, metric]

        improvement = (
            100 * (baseline - value) / baseline
            if baseline > 0 else np.nan
        )

        print(f"{metric}: {improvement:+.2f}%")

# ======================================================
# IMPROVEMENT OF DYNAMIC VS CONSTANT MIXTURE
# ======================================================

print("\n========== M2 VS M1 ==========")

for metric in [
    "MAE",
    "RMSE",
    "CRPS",
    "EnergyScore"
]:

    baseline = metrics_df.loc["M1", metric]
    value = metrics_df.loc["M2", metric]

    improvement = (
        100 * (baseline - value) / baseline
        if baseline > 0 else np.nan
    )

    print(f"{metric}: {improvement:+.2f}%")

# ======================================================
# FIGURE 1: PRICE FORECASTS
# ======================================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(18, 15),
    sharex=True
)

for ax, (model_id, config) in zip(
    axes,
    MODELS.items()
):

    results = all_results[model_id]
    metrics = metrics_df.loc[model_id]

    ax.fill_between(
        results["Date"],
        results["Q05"],
        results["Q95"],
        color=config["color"],
        alpha=0.15,
        label="90% prediction interval"
    )

    ax.plot(
        results["Date"],
        results["RealPrice"],
        color="red",
        linewidth=1.3,
        label="Real prices"
    )

    ax.plot(
        results["Date"],
        results["SimulatedMean"],
        color=config["color"],
        linewidth=1.5,
        label="Mean forecast"
    )

    metrics_text = (
        f"MAE: {metrics['MAE']:.2f}\n"
        f"RMSE: {metrics['RMSE']:.2f}\n"
        f"CRPS: {metrics['CRPS']:.2f}\n"
        f"Energy Score: {metrics['EnergyScore']:.2f}\n"
        f"Coverage: {metrics['Coverage90']:.1%}\n"
        f"Volatility ratio: "
        f"{metrics['ScenarioVolatilityRatio']:.3f}"
    )

    ax.text(
        0.02,
        0.97,
        metrics_text,
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=9,
        bbox=dict(
            boxstyle="round",
            facecolor="white",
            alpha=0.9
        )
    )

    ax.set_title(
        f"{model_id} - {config['name']}"
    )

    ax.set_ylabel("Price (EUR/MWh)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)

# Common vertical scale for fair visual comparison

lower = min(
    min(r["Q05"].min(), r["RealPrice"].min())
    for r in all_results.values()
)

upper = max(
    max(r["Q95"].max(), r["RealPrice"].max())
    for r in all_results.values()
)

margin = 0.05 * (upper - lower)

for ax in axes:
    ax.set_ylim(lower - margin, upper + margin)

axes[-1].set_xlabel("Date")

fig.suptitle(
    "France Day-Ahead Electricity Prices - Model Comparison 2025",
    fontsize=16
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "comparison_prices_2025.png",
    dpi=200
)

# ======================================================
# FIGURE 2: ROLLING CORRELATIONS
# ======================================================

fig, axes = plt.subplots(
    2, 1,
    figsize=(17, 9),
    sharex=True
)

for model_id, config in MODELS.items():

    results = all_results[model_id]

    axes[0].plot(
        results["Date"],
        results["RollingPriceCorrelation"],
        color=config["color"],
        linewidth=1.6,
        label=model_id
    )

    axes[1].plot(
        results["Date"],
        results["RollingVariationCorrelation"],
        color=config["color"],
        linewidth=1.6,
        label=model_id
    )

axes[0].set_title("30-day rolling price correlation")

axes[1].set_title("30-day rolling variation correlation")

for ax in axes:

    ax.axhline(
        0,
        color="black",
        linestyle="--"
    )

    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Correlation")
    ax.legend()
    ax.grid(alpha=0.25)

axes[-1].set_xlabel("Date")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "comparison_correlations_2025.png",
    dpi=200
)

# ======================================================
# FIGURE 3: VOLATILITY COMPARISON
# ======================================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(17, 12),
    sharex=True
)

axes[0].plot(
    reference["Date"],
    reference["RollingRealVolatility"],
    color="red",
    linewidth=2,
    label="Real volatility"
)

axes[1].plot(
    all_weekly["M0"]["PredictionDate"],
    all_weekly["M0"]["RollingRealScenarioVolatility"],
    color="red",
    linewidth=2,
    label="Real weekly volatility"
)

for model_id, config in MODELS.items():

    results = all_results[model_id]
    weekly = all_weekly[model_id]

    axes[0].plot(
        results["Date"],
        results["RollingMeanVolatility"],
        color=config["color"],
        linewidth=1.6,
        label=model_id
    )

    axes[1].plot(
        weekly["PredictionDate"],
        weekly["RollingScenarioVolatility"],
        color=config["color"],
        linewidth=1.6,
        label=model_id
    )

    axes[2].plot(
        weekly["PredictionDate"],
        weekly["RollingScenarioVolatilityRatio"],
        color=config["color"],
        linewidth=1.6,
        label=model_id
    )

axes[0].set_title("Mean forecast volatility - 30 days")

axes[1].set_title("Scenario volatility - 4-week average")

axes[2].set_title("Scenario / real volatility ratio")

axes[2].axhline(
    1,
    color="black",
    linestyle="--",
    label="Ideal ratio"
)

axes[0].set_ylabel("EUR/MWh")
axes[1].set_ylabel("EUR/MWh")
axes[2].set_ylabel("Ratio")

for ax in axes:
    ax.legend()
    ax.grid(alpha=0.25)

axes[-1].set_xlabel("Date")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "comparison_volatility_2025.png",
    dpi=200
)

# ======================================================
# FIGURE 4: PROBABILISTIC PERFORMANCE
# ======================================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(17, 12),
    sharex=True
)

for model_id, config in MODELS.items():

    results = all_results[model_id]
    weekly = all_weekly[model_id]

    axes[0].plot(
        results["Date"],
        results["RollingCRPS"],
        color=config["color"],
        linewidth=1.6,
        label=model_id
    )

    axes[1].plot(
        weekly["PredictionDate"],
        weekly["EnergyScore"]
        .rolling(WEEKLY_ROLLING_WINDOW)
        .mean(),
        color=config["color"],
        linewidth=1.6,
        label=model_id
    )

    axes[2].plot(
        results["Date"],
        results["RollingCoverage90"],
        color=config["color"],
        linewidth=1.6,
        label=model_id
    )

axes[0].set_title("Rolling CRPS - lower is better")

axes[1].set_title("Rolling Energy Score - lower is better")

axes[2].set_title("Rolling 90% interval coverage")

axes[2].axhline(
    0.90,
    color="black",
    linestyle="--",
    label="Target coverage"
)

axes[2].set_ylim(0, 1.05)

axes[0].set_ylabel("CRPS")
axes[1].set_ylabel("Energy Score")
axes[2].set_ylabel("Coverage")

for ax in axes:
    ax.legend()
    ax.grid(alpha=0.25)

axes[-1].set_xlabel("Date")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "comparison_probabilistic_scores_2025.png",
    dpi=200
)

# ======================================================
# FIGURE 5: DYNAMIC REGIME ANALYSIS
# ======================================================

if DIAGNOSTICS_FILE.exists():

    diagnostics = pd.read_csv(DIAGNOSTICS_FILE)

    diagnostics["PredictionDate"] = pd.to_datetime(
        diagnostics["PredictionDate"]
    )

    diagnostics = diagnostics.sort_values(
        "PredictionDate"
    )

    diagnostics = diagnostics.merge(
        all_weekly["M2"][
            [
                "PredictionDate",
                "RealWeeklyVolatility"
            ]
        ],
        on="PredictionDate",
        how="inner",
        validate="one_to_one"
    )

    VOLATILITY_THRESHOLD = 19.61353849

    diagnostics["RealRegime"] = (
        diagnostics["RealWeeklyVolatility"]
        > VOLATILITY_THRESHOLD
    ).astype(int)

    regime_brier = np.mean(
        (
            diagnostics["Rho"]
            - diagnostics["RealRegime"]
        )**2
    )

    print("\n========== DYNAMIC REGIME DIAGNOSTICS ==========")

    print(
        f"Average turbulence probability: "
        f"{diagnostics['Rho'].mean():.4f}"
    )

    print(
        f"Actual turbulence frequency: "
        f"{diagnostics['RealRegime'].mean():.4f}"
    )

    print(
        f"Regime Brier score: {regime_brier:.4f}"
    )

    print(
        f"Average calm volatility: "
        f"{diagnostics['CalmVolatility'].mean():.4f}"
    )

    print(
        f"Average turbulent volatility: "
        f"{diagnostics['TurbulentVolatility'].mean():.4f}"
    )

    fig, axes = plt.subplots(
        4, 1,
        figsize=(17, 14),
        sharex=True
    )

    # --------------------------------------------------
    # LOGISTIC WEIGHTS
    # --------------------------------------------------

    axes[0].plot(
        diagnostics["PredictionDate"],
        diagnostics["WeightTurbulent"],
        color="red",
        linewidth=1.8,
        label="Turbulent weight"
    )

    axes[0].plot(
        diagnostics["PredictionDate"],
        diagnostics["WeightCalm"],
        color="green",
        linewidth=1.8,
        label="Calm weight"
    )

    axes[0].scatter(
        diagnostics["PredictionDate"],
        diagnostics["RealRegime"],
        color="black",
        s=15,
        alpha=0.5,
        label="Observed regime"
    )

    axes[0].axhline(
        0.5,
        color="black",
        linestyle="--"
    )

    axes[0].set_ylim(-0.05, 1.05)

    axes[0].set_title(
        "Dynamic logistic gating probabilities"
    )

    axes[0].set_ylabel("Probability")

    # --------------------------------------------------
    # REGIME VOLATILITY
    # --------------------------------------------------

    axes[1].plot(
        diagnostics["PredictionDate"],
        diagnostics["CalmVolatility"],
        color="green",
        label="Calm diffusion"
    )

    axes[1].plot(
        diagnostics["PredictionDate"],
        diagnostics["TurbulentVolatility"],
        color="darkorange",
        label="Turbulent diffusion"
    )

    axes[1].plot(
        diagnostics["PredictionDate"],
        diagnostics["MixtureVolatility"],
        color="navy",
        label="Dynamic mixture"
    )

    axes[1].plot(
        diagnostics["PredictionDate"],
        diagnostics["RealWeeklyVolatility"],
        color="red",
        linestyle="--",
        label="Real volatility"
    )

    axes[1].axhline(
        VOLATILITY_THRESHOLD,
        color="black",
        linestyle=":",
        label="Regime threshold"
    )

    axes[1].set_title(
        "Weekly volatility by diffusion model"
    )

    axes[1].set_ylabel("EUR/MWh")

    # --------------------------------------------------
    # SCENARIO ALLOCATION
    # --------------------------------------------------

    axes[2].stackplot(
        diagnostics["PredictionDate"],
        diagnostics["NCalm"],
        diagnostics["NTurbulent"],
        colors=["green", "darkorange"],
        alpha=0.65,
        labels=[
            "Calm scenarios",
            "Turbulent scenarios"
        ]
    )

    axes[2].set_title(
        "Dynamic allocation of generated scenarios"
    )

    axes[2].set_ylabel("Number of scenarios")

    # --------------------------------------------------
    # REGIME CONSISTENCY
    # --------------------------------------------------

    axes[3].plot(
        diagnostics["PredictionDate"],
        diagnostics["CalmConsistency"],
        color="green",
        linewidth=1.6,
        label="Calm consistency"
    )

    axes[3].plot(
        diagnostics["PredictionDate"],
        diagnostics["TurbulentConsistency"],
        color="darkorange",
        linewidth=1.6,
        label="Turbulent consistency"
    )

    axes[3].axhline(
        1,
        color="black",
        linestyle="--"
    )

    axes[3].set_ylim(0, 1.05)

    axes[3].set_title(
        "Generated scenario regime consistency"
    )

    axes[3].set_ylabel("Consistency")
    axes[3].set_xlabel("Date")

    for ax in axes:
        ax.legend(loc="upper right")
        ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "dynamic_regime_analysis_2025.png",
        dpi=200
    )

else:

    print(
        "\nWarning: dynamic diagnostics file not found."
    )

# ======================================================
# FINAL OUTPUT
# ======================================================

print("\n========== ANALYSIS COMPLETED ==========")

print(f"Results directory: {OUTPUT_DIR}")

plt.show()