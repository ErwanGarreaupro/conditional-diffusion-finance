import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
    confusion_matrix
)

# ======================================================
# CONFIGURATION
# ======================================================

PRICE_FILE = "france_day_ahead_daily.csv"
REGIME_FILE = "market_regimes.csv"

VOL_WINDOW = 7
VOL_OF_VOL_WINDOW = 14

# ======================================================
# LOAD DATA
# ======================================================

prices = pd.read_csv(
    PRICE_FILE,
    parse_dates=["Date"]
)

prices = prices.sort_values("Date").reset_index(drop=True)

regimes = pd.read_csv(
    REGIME_FILE,
    parse_dates=["TargetStart", "TargetEnd"]
)

# ======================================================
# HISTORICAL VOLATILITY
# ======================================================

prices["PriceVariation"] = prices["Price"].diff()

prices["HistoricalVolatility"] = (
    prices["PriceVariation"]
    .rolling(VOL_WINDOW)
    .std()
)

# ======================================================
# VOLATILITY OF VOLATILITY
# ======================================================

prices["VolOfVol"] = (
    prices["HistoricalVolatility"]
    .rolling(VOL_OF_VOL_WINDOW)
    .std()
)

# ======================================================
# AVOID DATA LEAKAGE
# ======================================================

# For a target starting on date t, only use information
# available up to date t-1.

prices["TurbulenceScore"] = prices["VolOfVol"].shift(1)

# ======================================================
# MERGE FEATURES AND TARGET REGIMES
# ======================================================

data = regimes.merge(
    prices[["Date", "TurbulenceScore"]],
    left_on="TargetStart",
    right_on="Date",
    how="left",
    validate="one_to_one"
)

data = data.dropna(
    subset=["TurbulenceScore", "Regime"]
).reset_index(drop=True)

# ======================================================
# CHRONOLOGICAL SPLIT
# ======================================================

train = data[data["Split"] == "train"].copy()

validation = data[
    data["Split"] == "validation"
].copy()

test = data[data["Split"] == "test"].copy()

features = ["TurbulenceScore"]

X_train = train[features]
y_train = train["Regime"]

X_val = validation[features]
y_val = validation["Regime"]

# ======================================================
# LOGISTIC REGRESSION
# ======================================================

model = LogisticRegression(
    C=1.0,
    max_iter=1000
)

model.fit(X_train, y_train)

# ======================================================
# LOGISTIC PARAMETERS
# ======================================================

beta_0 = model.intercept_[0]
beta_1 = model.coef_[0, 0]

s = beta_1

tau = (
    -beta_0 / beta_1
    if abs(beta_1) > 1e-10
    else np.nan
)

print("\n========== LOGISTIC PARAMETERS ==========")

print(f"Beta 0: {beta_0:.8f}")
print(f"Beta 1: {beta_1:.8f}")

print(f"Slope s: {s:.8f}")
print(f"Threshold tau: {tau:.8f}")

# ======================================================
# PREDICT REGIME PROBABILITIES
# ======================================================

data["Rho"] = model.predict_proba(
    data[features]
)[:, 1]

data["WeightCalm"] = 1.0 - data["Rho"]
data["WeightTurbulent"] = data["Rho"]

data["PredictedRegime"] = (
    data["Rho"] >= 0.5
).astype(int)

# ======================================================
# EVALUATION
# ======================================================

def evaluate(name, subset):

    y_true = subset["Regime"]
    probabilities = subset["Rho"]
    predictions = subset["PredictedRegime"]

    print(f"\n========== {name} ==========")

    print(f"Number of windows: {len(subset)}")

    print(
        f"Accuracy: "
        f"{accuracy_score(y_true, predictions):.4f}"
    )

    if y_true.nunique() == 2:
        print(
            f"ROC AUC: "
            f"{roc_auc_score(y_true, probabilities):.4f}"
        )

    print(
        f"Brier score: "
        f"{brier_score_loss(y_true, probabilities):.4f}"
    )

    print(
        f"Log loss: "
        f"{log_loss(y_true, probabilities, labels=[0, 1]):.4f}"
    )

    print(
        f"Mean predicted turbulence: "
        f"{probabilities.mean():.4f}"
    )

    print(
        f"Actual turbulence frequency: "
        f"{y_true.mean():.4f}"
    )

    print("Confusion matrix:")

    print(
        confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        )
    )

    # Baseline: constant training turbulence frequency
    baseline = np.full(
        len(subset),
        y_train.mean()
    )

    print(
        f"Baseline Brier score: "
        f"{brier_score_loss(y_true, baseline):.4f}"
    )


evaluate("TRAINING", data[data["Split"] == "train"])

evaluate("VALIDATION", data[data["Split"] == "validation"])

# ======================================================
# EXPORT LOGISTIC PARAMETERS
# ======================================================

with open("regime_logistic_parameters.txt", "w") as file:

    file.write(f"{beta_0:.17g}\n")
    file.write(f"{beta_1:.17g}\n")

# ======================================================
# EXPORT BACKTEST WEIGHTS
# ======================================================

weights = data[data["Split"] == "test"].copy()

weights = weights[
    [
        "TargetStart",
        "TurbulenceScore",
        "Rho",
        "WeightCalm",
        "WeightTurbulent"
    ]
]

weights = weights.rename(
    columns={"TargetStart": "PredictionDate"}
)

weights.to_csv(
    "regime_weights_2025.csv",
    index=False,
    date_format="%Y-%m-%d"
)

# ======================================================
# VISUALIZATION
# ======================================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(14, 12),
    constrained_layout=True
)

# Only training and validation for model selection
dev = data[data["Split"] != "test"]

# ------------------------------------------------------
# GRAPH 1: LOGISTIC GATING OPERATOR
# ------------------------------------------------------

v_grid = np.linspace(
    0,
    dev["TurbulenceScore"].max() * 1.1,
    300
)

grid = pd.DataFrame({
    "TurbulenceScore": v_grid
})

rho_grid = model.predict_proba(grid)[:, 1]

axes[0].plot(
    v_grid,
    rho_grid,
    color="blue",
    label="Logistic gating operator"
)

axes[0].scatter(
    train["TurbulenceScore"],
    train["Regime"],
    alpha=0.15,
    s=10,
    color="gray",
    label="Training observations"
)

if np.isfinite(tau):
    axes[0].axvline(
        tau,
        color="red",
        linestyle="--",
        label=f"Tau = {tau:.2f}"
    )

axes[0].axhline(
    0.5,
    color="black",
    linestyle=":"
)

axes[0].set_title("Calibrated logistic gating operator")
axes[0].set_xlabel("Volatility of volatility")
axes[0].set_ylabel("Turbulence probability")
axes[0].set_ylim(-0.05, 1.05)
axes[0].legend()
axes[0].grid(alpha=0.3)

# ------------------------------------------------------
# GRAPH 2: HISTORICAL TURBULENCE SCORE
# ------------------------------------------------------

axes[1].plot(
    dev["TargetStart"],
    dev["TurbulenceScore"],
    color="orange"
)

axes[1].set_title("Historical turbulence score")
axes[1].set_ylabel("Volatility of volatility")
axes[1].grid(alpha=0.3)

# ------------------------------------------------------
# GRAPH 3: PREDICTED REGIME PROBABILITIES
# ------------------------------------------------------

axes[2].plot(
    dev["TargetStart"],
    dev["WeightTurbulent"],
    color="red",
    label="Turbulent weight"
)

axes[2].plot(
    dev["TargetStart"],
    dev["WeightCalm"],
    color="green",
    label="Calm weight"
)

axes[2].axhline(
    0.5,
    color="black",
    linestyle="--"
)

axes[2].set_title("Dynamic convex mixture weights")
axes[2].set_ylabel("Probability")
axes[2].set_ylim(0, 1)
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.savefig(
    "regime_logistic_calibration.png",
    dpi=150
)

print("\n========== FILES GENERATED ==========")

print("regime_logistic_parameters.txt")
print("regime_weights_2025.csv")
print("regime_logistic_calibration.png")

plt.show()