import yfinance as yf
import pandas as pd

start_date = "2019-01-01"

us = [
    "CHRW","EXPD","FDX","UPS","HST","BKNG","CCL","EXPE","MAR",
    "RCL","CSX","NSC","UNP","DAL","LUV"
]

india = [
    "EIHOTEL.NS","HLVLTD.NS","INDHOTEL.NS","MHRIL.NS",
    "SCI.NS","CCRI.NS","IL%26FSTRANS.NS","TCI.NS"
]

eu_uk = [
    "IHG.L","WTB.L","CCL.L","IAG.L","EZJ.L","LHA.DE",
    "RYA.IR","FGP.L","DSV.CO","BPOST.BR","ADP.PA","AC.PA","AF.PA"
]

def download_data(tickers):
    data = yf.download(
        tickers,
        start=start_date,
        auto_adjust=True,
        group_by="ticker",
        threads=True
    )
    data.columns = data.columns.get_level_values(1)
    data = data['Close']
    
    return data

us_data = download_data(us)
us_data.columns = us
india_data = download_data(india)
india_data.columns = india
eu_uk_data = download_data(eu_uk)
eu_uk_data.columns = eu_uk

with pd.ExcelWriter("C:\\Users\\aviji\\Desktop\\NMIMS_PROJECT\\Output\\travel_tourism_logistics_2019_onwards.xlsx", engine="openpyxl") as writer:
    us_data.to_excel(writer, sheet_name="US")
    india_data.to_excel(writer, sheet_name="India")
    eu_uk_data.to_excel(writer, sheet_name="EU_UK")