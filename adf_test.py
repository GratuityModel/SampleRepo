import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller

returns_path = r"C:\Users\aviji\Desktop\NMIMS_PROJECT\Output\travel_tourism_logistics_returns.csv"

df = pd.read_csv(returns_path, index_col=0, parse_dates=True)

results_txt_path = r"C:\Users\aviji\Desktop\NMIMS_PROJECT\Output\adf_results.txt"
results_csv_path = r"C:\Users\aviji\Desktop\NMIMS_PROJECT\Output\adf_pass_fail.csv"

summary_list = []

with open(results_txt_path, "w") as f:
    for col in df.columns:
        series = df[col].dropna()
        
        f.write(f"\n==============================\n")
        f.write(f"Series: {col}\n")
        f.write(f"==============================\n")
        
        if series.empty:
            f.write("Series Missing\n")
            summary_list.append([col, "Series Missing"])
            continue
        
        try:
            adf_result = adfuller(series)
            adf_stat = adf_result[0]
            p_value = adf_result[1]
            critical_values = adf_result[4]
            
            f.write(f"ADF Statistic: {adf_stat}\n")
            f.write(f"P-value: {p_value}\n")
            f.write("Critical Values:\n")
            for key, value in critical_values.items():
                f.write(f"   {key}: {value}\n")
            
            if p_value < 0.05:
                decision = "Passed (Stationary)"
            else:
                decision = "Failed (Non-Stationary)"
            
            f.write(f"Decision: {decision}\n")
            summary_list.append([col, decision])
        
        except Exception as e:
            f.write("Series Missing\n")
            summary_list.append([col, "Series Missing"])

summary_df = pd.DataFrame(summary_list, columns=["Series", "ADF_Result"])
summary_df.to_csv(results_csv_path, index=False)