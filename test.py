import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from arch import arch_model
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller


# PATH SETUP
base_path = r"C:\Users\aviji\Desktop\NMIMS_PROJECT\Output"
returns_path = os.path.join(base_path, "travel_tourism_logistics_returns.csv")

output_folder = os.path.join(base_path, "covid_volatility_study")
os.makedirs(output_folder, exist_ok=True)


# LOAD RETURNS
returns = pd.read_csv(returns_path, index_col=0, parse_dates=True)

# Country grouping
US = ["CHRW","EXPD","FDX","UPS","HST","BKNG","CCL","EXPE","MAR","RCL","CSX","NSC","UNP","DAL","LUV"]
INDIA = ["EIHOTEL.NS","HLVLTD.NS","INDHOTEL.NS","MHRIL.NS","SCI.NS","CCRI.NS","IL%26FSTRANS.NS","TCI.NS"]
EU_UK = ["IHG.L","WTB.L","CCL.L","IAG.L","EZJ.L","LHA.DE","RYA.IR","FGP.L","DSV.CO","BPOST.BR","ADP.PA","AC.PA","AF.PA"]

US = [c for c in US if c in returns.columns]
INDIA = [c for c in INDIA if c in returns.columns]
EU_UK = [c for c in EU_UK if c in returns.columns]

country_returns = pd.DataFrame(index=returns.index)
country_returns["US"] = returns[US].mean(axis=1, skipna=True)
country_returns["INDIA"] = returns[INDIA].mean(axis=1, skipna=True)
country_returns["EU_UK"] = returns[EU_UK].mean(axis=1, skipna=True)
country_returns = country_returns.dropna(how="all")


# SUB-SAMPLE DEFINITIONS
periods = {
    "Pre_COVID": ("2019-01-01","2020-03-10"),
    "COVID_Crisis": ("2020-03-11","2020-11-08"),
    "Vaccine_Period": ("2020-11-09","2021-11-25"),
    "Post_COVID": ("2023-05-05", country_returns.index.max().strftime("%Y-%m-%d"))
}


# GJR-GARCH ESTIMATION
gjr_results = {}

for col in country_returns.columns:
    series = country_returns[col].dropna()*100
    
    model = arch_model(series, vol="GARCH", p=1, o=1, q=1, dist="t")
    res = model.fit(disp="off")
    
    gjr_results[col] = res
    
    with open(os.path.join(output_folder, f"GJR_{col}_summary.txt"), "w") as f:
        f.write(str(res.summary()))


# CONDITIONAL VOLATILITY EXTRACTION
vol_df = pd.DataFrame(index=country_returns.index)

for col in country_returns.columns:
    vol_df[col] = gjr_results[col].conditional_volatility

vol_df.to_csv(os.path.join(output_folder, "conditional_volatility.csv"))

# Plot conditional volatility
plt.figure(figsize=(12,6))
for col in vol_df.columns:
    plt.plot(vol_df.index, vol_df[col], label=col)
plt.legend()
plt.title("Conditional Volatility (GJR-GARCH)")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "conditional_volatility.png"))
plt.close()


# VAR MODEL ON VOLATILITY
vol_clean = vol_df.dropna()

model = VAR(vol_clean)
var_res = model.fit(maxlags=5)

with open(os.path.join(output_folder, "VAR_summary.txt"), "w") as f:
    f.write(str(var_res.summary()))


#  DIEBOLD-YILMAZ SPILLOVER INDEX
fevd = var_res.fevd(10)

n_vars = len(vol_clean.columns)
horizon = 9   # 10th step (0-indexed)

spill_matrix = np.zeros((n_vars, n_vars))

for i in range(n_vars):
    spill_matrix[i, :] = fevd.decomp[i, horizon, :]

spill_df = pd.DataFrame(
    spill_matrix,
    index=vol_clean.columns,
    columns=vol_clean.columns
)

spill_df.to_csv(os.path.join(output_folder, "spillover_matrix.csv"))

total_spillover = 100 * (
    spill_df.values.sum() - np.trace(spill_df.values)
) / spill_df.values.sum()

with open(os.path.join(output_folder, "total_spillover.txt"), "w") as f:
    f.write(f"Total Spillover Index: {total_spillover:.2f}%")

# Heatmap
plt.figure(figsize=(6,5))
plt.imshow(spill_df, cmap="viridis")
plt.xticks(range(len(spill_df.columns)), spill_df.columns)
plt.yticks(range(len(spill_df.index)), spill_df.index)
plt.colorbar()
plt.title("Spillover Matrix")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "spillover_heatmap.png"))
plt.close()


#SUB-SAMPLE SPILLOVER COMPARISON
subsample_results = []

for name, (start, end) in periods.items():
    sub = vol_df.loc[start:end].dropna()
    
    if len(sub) < 50:
        continue
    
    var_sub = VAR(sub).fit(maxlags=3)
    fevd_sub = var_sub.fevd(10)
    n_vars = len(sub.columns)
    horizon = 9

    mat = np.zeros((n_vars, n_vars))
    for i in range(n_vars):
        mat[i, :] = fevd_sub.decomp[i, horizon, :]
    
    total = 100 * (mat.sum() - np.trace(mat)) / mat.sum()
    subsample_results.append([name, total])

sub_df = pd.DataFrame(subsample_results, columns=["Period","Total_Spillover"])
sub_df.to_csv(os.path.join(output_folder, "subsample_spillover.csv"), index=False)

# Bar chart
plt.figure(figsize=(8,5))
plt.bar(sub_df["Period"], sub_df["Total_Spillover"])
plt.title("Spillover Across Periods")
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "subsample_spillover.png"))
plt.close()

# METHODOLOGY EXPLANATION – VOLATILITY SPILLOVER STUDY

# OVERALL OBJECTIVE

# Goal:
# To examine whether volatility spillovers occurred across
# US, INDIA, and EU_UK travel/logistics sectors during COVID.

# Approach:
# Step 1: Estimate asymmetric volatility (GJR-GARCH)
# Step 2: Extract conditional volatility
# Step 3: Model volatility interactions using VAR
# Step 4: Compute Diebold-Yilmaz Spillover Index
# Step 5: Compare across COVID sub-periods

# WHY COUNTRY-LEVEL AVERAGING?
# We compute country-level returns as the cross-sectional mean of firms.

# Why?
# - Reduces firm-specific noise
# - Captures systemic country-level sectoral risk
# - Allows macro-level spillover interpretation
# - Avoids dimensional explosion in VAR

# GJR-GARCH MODEL

# Model Used:
# arch_model(series, vol="GARCH", p=1, o=1, q=1, dist="t")

# This is a GJR-GARCH(1,1) model.

# Mathematical form:
# r_t = μ + ε_t
# ε_t = σ_t * z_t
# σ_t^2 = ω + α ε_{t-1}^2 + γ ε_{t-1}^2 I(ε_{t-1} < 0) + β σ_{t-1}^2


# Hyperparameters Used:
# p = 1 → one ARCH term
# q = 1 → one GARCH term
# o = 1 → one asymmetric (leverage) term
# dist = "t" → Student-t distribution


# WHY GJR-GARCH?
# Standard GARCH assumes symmetric response to shocks.
# But financial markets react stronger to negative shocks.

# γ (gamma) measures asymmetry:
# - γ > 0 → negative shocks increase volatility more
# - γ = 0 → symmetric response

# During COVID, we expect:
# - Strong asymmetry
# - Larger response to bad news


# WHY (1,1) SPECIFICATION?
# Empirically, GARCH(1,1) is sufficient for daily returns.
# It captures:
# - Short-run shock (α)
# - Volatility persistence (β)

# Higher orders rarely improve fit materially.


# WHY STUDENT-t DISTRIBUTION?
# Financial returns are fat-tailed.
# Normal distribution underestimates extreme events.

# Student-t:
# - Captures excess kurtosis
# - Better crisis modeling
# - More realistic tail risk estimation




# CONDITIONAL VOLATILITY
# After estimating GJR-GARCH, we extract:
# σ_t = conditional_volatility
# This represents time-varying risk.
# Why use conditional volatility instead of raw returns?

# - Returns contain noise
# - Spillovers occur in volatility transmission
# - Crisis contagion shows up in risk channels


# VECTOR AUTOREGRESSION (VAR)

# Model Used:
# VAR(volatility_series)
# fit(maxlags=5)
# VAR(p) general form:
# Y_t = A1 Y_{t-1} + A2 Y_{t-2} + ... + Ap Y_{t-p} + ε_t

# Where:
# Y_t = [σ_US, σ_INDIA, σ_EU]^T


# WHY VAR?
# To capture dynamic interactions between countries.
# It models how past volatility in one country affects others.

# WHY maxlags=5?

# Daily data.
# 5 lags ≈ one trading week.
# Captures short-term transmission.
# Prevents overfitting.

# WHAT DOES VAR ESTIMATE?
# It estimates:
# - Cross-country influence
# - Feedback loops
# - Persistence of shocks


# FEVD (Forecast Error Variance Decomposition)

# fevd = var_res.fevd(10)
# Horizon = 10 days.
# FEVD answers:
# "What percentage of forecast error variance in country i
#  is explained by shocks from country j?"

# WHY 10-DAY HORIZON?
# - Captures short-to-medium term spillover
# - Reflects short crisis transmission window
# - Common in Diebold-Yilmaz literature

# FEVD produces a matrix:
# spill_matrix[i,j] =
# % contribution of shocks in j to volatility of i

# DIEBOLD-YILMAZ SPILLOVER INDEX
# Total Spillover Index:
# S = 100 * (sum(off-diagonal elements) / total variance)
# Interpretation:
# - High value → strong cross-market contagion
# - Low value → markets independent
# Measures systemic interconnectedness.


# SUB-SAMPLE ANALYSIS
# Periods Defined:
# Pre-COVID        : Baseline normal regime
# COVID Crisis     : Initial systemic shock
# Vaccine Period   : Recovery and optimism
# Post-COVID       : Normalization regime

# Why split periods?

# - Spillovers are regime-dependent
# - Crisis periods show stronger contagion
# - Allows structural break comparison

# EXPECTED ECONOMIC INTERPRETATION
# During COVID Crisis:
# - γ should increase
# - Spillover index should spike
# - US-EU link strongest

# Vaccine Period:
# - Spillover declines
# - Volatility normalizes

# Post-COVID:
# - Lower interconnectedness
# - Possible partial decoupling


# STATISTICAL ASSUMPTIONS


# GARCH Assumes:
# - Conditional heteroskedasticity
# - Stationary returns
# - Finite variance

# VAR Assumes:
# - Stationary volatility series
# - Linear dynamics

# FEVD Assumes:
# - Stable VAR
# - No explosive roots