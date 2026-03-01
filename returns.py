import pandas as pd

file_path = r"C:\Users\aviji\Desktop\NMIMS_PROJECT\Output\travel_tourism_logistics_2019_onwards.xlsx"

xls = pd.ExcelFile(file_path)

all_returns = []

for sheet in xls.sheet_names:
    df = pd.read_excel(xls, sheet_name=sheet, index_col=0, parse_dates=True)
    df = df.dropna(how="all")  # remove fully empty rows
    returns = df.pct_change()  # compute returns
    all_returns.append(returns)

# Combine all sheets
returns_df = pd.concat(all_returns, axis=1)
returns_df = returns_df.sort_index()
returns_df = returns_df.dropna(axis=1, how="all")  # drop columns that are all NaN
returns_df = returns_df.dropna()  


output_path = r"C:\Users\aviji\Desktop\NMIMS_PROJECT\Output\travel_tourism_logistics_returns.csv"
returns_df.to_csv(output_path)
