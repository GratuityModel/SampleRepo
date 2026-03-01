import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf

# Paths
returns_path = r"C:\Users\aviji\Desktop\NMIMS_PROJECT\Output\travel_tourism_logistics_returns.csv"
output_folder = r"C:\Users\aviji\Desktop\NMIMS_PROJECT\Output\data_diagnostics"

os.makedirs(output_folder, exist_ok=True)

# Load data
returns = pd.read_csv(returns_path, index_col=0, parse_dates=True)
returns = returns.dropna(axis=1, how="all")



US = ["CHRW","EXPD","FDX","UPS","HST","BKNG","CCL","EXPE","MAR","RCL","CSX","NSC","UNP","DAL","LUV"]
INDIA = ["EIHOTEL.NS","HLVLTD.NS","INDHOTEL.NS","MHRIL.NS","SCI.NS","CCRI.NS","IL%26FSTRANS.NS","TCI.NS"]
EU_UK = ["IHG.L","WTB.L","CCL.L","IAG.L","EZJ.L","LHA.DE","RYA.IR","FGP.L","DSV.CO","BPOST.BR","ADP.PA","AC.PA","AF.PA"]

# Keep only available columns
US = [c for c in US if c in returns.columns]
INDIA = [c for c in INDIA if c in returns.columns]
EU_UK = [c for c in EU_UK if c in returns.columns]


# Create equal-weight country returns

country_returns = pd.DataFrame(index=returns.index)


if US:
    country_returns["US"] = returns[US].mean(axis=1, skipna=True)

if INDIA:
    country_returns["INDIA"] = returns[INDIA].mean(axis=1, skipna=True)

if EU_UK:
    country_returns["EU_UK"] = returns[EU_UK].mean(axis=1, skipna=True)

country_returns = country_returns.dropna(how="all")

#  Country Returns Plot

plt.figure(figsize=(12,6))
for col in country_returns.columns:
    plt.plot(country_returns.index, country_returns[col], label=col)
plt.title("Country-Level Returns")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "01_country_returns.png"))
plt.close()


# Squared Returns

plt.figure(figsize=(12,6))
for col in country_returns.columns:
    plt.plot(country_returns.index, country_returns[col]**2, label=col)
plt.title("Country-Level Squared Returns")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "02_country_squared_returns.png"))
plt.close()


# ACF of Squared Returns

for col in country_returns.columns:
    plt.figure(figsize=(8,4))
    plot_acf(country_returns[col]**2, lags=40)
    plt.title(f"ACF Squared Returns - {col}")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, f"03_acf_squared_{col}.png"))
    plt.close()


# Rolling Volatility (20-day)

rolling_vol = country_returns.rolling(20).std()

plt.figure(figsize=(12,6))
for col in rolling_vol.columns:
    plt.plot(rolling_vol.index, rolling_vol[col], label=col)
plt.title("Country-Level Rolling Volatility (20-day)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "04_country_rolling_vol.png"))
plt.close()


#  Rolling Correlation (60-day)

countries = country_returns.columns.tolist()

for i in range(len(countries)):
    for j in range(i+1, len(countries)):
        pair = (countries[i], countries[j])
        rolling_corr = country_returns[pair[0]].rolling(60).corr(country_returns[pair[1]])
        
        plt.figure(figsize=(10,5))
        plt.plot(rolling_corr)
        plt.title(f"Rolling Correlation: {pair[0]} vs {pair[1]}")
        plt.tight_layout()
        filename = f"05_rolling_corr_{pair[0]}_{pair[1]}.png"
        plt.savefig(os.path.join(output_folder, filename))
        plt.close()



# ----------------------------------------------------------
# COUNTRY RETURNS PLOT
# Definition:
# Displays daily country-level portfolio returns over time.
# Purpose:
# Used to visually inspect volatility clustering, extreme shocks,
# and structural breaks (e.g., COVID onset).
# Interpretation:
# Large spikes and clustered fluctuations indicate time-varying volatility.
# ----------------------------------------------------------


# ----------------------------------------------------------
# SQUARED RETURNS PLOT
# Definition:
# Plots squared daily returns to emphasize magnitude of shocks.
# Purpose:
# Used to visually detect ARCH effects (volatility clustering).
# Interpretation:
# Persistent clusters of large squared returns indicate conditional
# heteroskedasticity, justifying GARCH-type modeling.
# ----------------------------------------------------------


# ----------------------------------------------------------
# ACF OF SQUARED RETURNS
# Definition:
# Autocorrelation Function of squared returns across lags.
# Purpose:
# Statistically tests for ARCH effects in the return series.
# Interpretation:
# Significant autocorrelation at early lags confirms volatility
# persistence and supports use of GARCH-family models.
# ----------------------------------------------------------

# ----------------------------------------------------------
# ROLLING VOLATILITY (20-DAY)
# Definition:
# Computes rolling standard deviation of returns over a 20-day window.
# Purpose:
# Measures time-varying volatility and identifies volatility regimes.
# Interpretation:
# Sharp spikes during crisis periods (e.g., COVID) indicate systemic shocks.
# ----------------------------------------------------------

# ----------------------------------------------------------
# ROLLING CORRELATION (60-DAY)
# Definition:
# Computes rolling correlation between country-level returns.
# Purpose:
# Detects dynamic co-movement and potential volatility spillover.
# Interpretation:
# Significant increases in correlation during crisis periods suggest
# contagion or cross-market transmission of shocks.
# ----------------------------------------------------------

# ----------------------------------------------------------
# RETURN DISTRIBUTION
# Definition:
# Histogram and kernel density estimate of daily returns.
# Purpose:
# Evaluates normality, skewness, and tail behavior.
# Interpretation:
# Fat tails and excess kurtosis indicate non-normality and justify
# use of Student-t innovations in volatility models.
# ----------------------------------------------------------

# ----------------------------------------------------------
# ACF OF RETURNS
# Definition:
# Autocorrelation Function of raw returns.
# Purpose:
# Tests for serial correlation in the mean process.
# Interpretation:
# Insignificant autocorrelation suggests returns follow a
# white-noise process and do not require AR terms.
# ----------------------------------------------------------




# FULL COUNTRY-LEVEL DIAGNOSTICS INTERPRETATION


# Special Event Dates:
# 1) COVID Start      : 2020-03-11
# 2) Vaccine News     : 2020-11-09
# 3) Omicron Variant  : 2021-11-26
# 4) COVID End (WHO)  : 2023-05-05



# COUNTRY-LEVEL RETURNS
# Observation:
# - Massive negative and positive spikes around March 2020.
# - EU_UK shows deeper downside movements than US and India.
# - India volatility increases but magnitude slightly smaller.
# - Around November 2020 (Vaccine news), volatility visibly compresses.
# - Omicron (Nov 2021) shows a moderate volatility shock.
# - By May 2023 (COVID end), volatility appears normalized.

# Interpretation:
# - COVID start caused a systemic global shock.
# - EU_UK appears most sensitive to pandemic-related disruption.
# - Vaccine announcement reduced uncertainty rapidly.
# - Omicron shock was temporary and less severe.
# - Markets had adapted by COVID end.

# Implication:
# - Clear structural break in March 2020.
# - Evidence of regime switching behavior.
# - Volatility modeling is necessary.



#  COUNTRY-LEVEL SQUARED RETURNS
# Observation:
# - Extremely high clustering of squared returns in March–June 2020.
# - EU_UK shows highest volatility burst.
# - Persistence lasts several months post-COVID start.
# - Smaller clusters appear during Omicron (late 2021).
# - Post-2023 volatility significantly lower.

# Interpretation:
# - Strong ARCH effect across all regions.
# - Volatility persistence clearly visible.
# - Crisis volatility lasted beyond initial announcement.

# Implication:
# - GARCH-family models are statistically justified.
# - Conditional heteroskedasticity present.



# ACF OF SQUARED RETURNS (US, INDIA, EU_UK)
# Observation:
# - Significant positive autocorrelation in early lags.
# - Gradual decay pattern (especially US and EU_UK).
# - India shows persistence but slightly weaker magnitude.

# Interpretation:
# - Strong volatility persistence.
# - Shocks have long memory.
# - EU_UK shows stronger persistence during crisis.

# Implication:
# - GARCH(1,1) appropriate baseline.
# - Consider GJR-GARCH for asymmetry testing.



# 20-DAY ROLLING VOLATILITY
# Observation Around Key Dates:

# COVID Start (2020-03-11):
# - Simultaneous sharp spike in all three regions.
# - EU_UK volatility highest (~0.075+).
# - US slightly lower but very elevated.
# - India increased but comparatively smoother.

# Vaccine (2020-11-09):
# - Clear decline in volatility shortly after.
# - Markets stabilized.
# - EU_UK recovery visible.

# Omicron (2021-11-26):
# - Moderate spike, much smaller than 2020.
# - Markets reacted but did not panic.

# COVID End (2023-05-05):
# - No major spike.
# - Volatility already normalized.

# Interpretation:
# - First COVID wave was systemic and global.
# - Subsequent shocks had diminishing impact.
# - Evidence of market learning/adaptation.



# ROLLING CORRELATIONS
# --- US vs EU_UK ---
# - Correlation spikes above 0.8 during early 2020.
# - Extremely high co-movement during crisis.
# - Gradual decline post-2021.
# - Still moderately high (0.4–0.6) post-COVID.

# Interpretation:
# - Strong contagion between US and EU during crisis.
# - Financial integration intensified shock transmission.

# --- US vs INDIA ---
# - Correlation increased during COVID but lower than US-EU.
# - More fluctuation post-2021.
# - India partially decouples during recovery periods.

# Interpretation:
# - India affected by global shock but less tightly integrated.
# - Spillover exists but weaker.

# --- INDIA vs EU_UK ---
# - Moderate correlation during COVID.
# - More volatile and sometimes negative in later years.
# - Indicates partial segmentation.

# Interpretation:
# - Spillover from Europe to India weaker than US-Europe channel.


# ==========================================================
# OVERALL DIAGNOSTIC CONCLUSIONS
# ==========================================================

# 1) Strong evidence of volatility clustering.
# 2) Significant ARCH effects across all regions.
# 3) Structural break at COVID start.
# 4) Strong contagion during first pandemic shock.
# 5) Diminishing contagion during Omicron.
# 6) Market normalization by 2023.
# 7) US-EU channel strongest spillover pathway.
# 8) India less synchronized, partial decoupling observed.