import yfinance as yf
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib . pyplot as plt

companies = {
    'AAPL': 'Apple',
    'AMD': 'AMD',
    'AMZN': 'Amazon',
    'MSFT': 'Microsoft',
    'NVDA': 'NVIDIA',
    'TSLA': 'Tesla',
    'IBM': 'IBM',
    'ORCL': 'Oracle',
    'CRM': 'Salesforce'
}

tickers = list ( companies . keys ( ) )

data = yf . download (
    tickers ,
    start = "2010-01-01" ,
    end = "2021-01-01" ,
    auto_adjust = False ,
    group_by = "column" ,
    multi_level_index = True ,
    progress = False
)

if "Adj Close" in data . columns . get_level_values ( 0 ) :
    close_prices = data [ "Adj Close" ]
else :
    close_prices = data [ "Close" ]

close_prices = close_prices . reindex ( columns = tickers )
close_prices = close_prices . rename ( columns = companies )

log_returns = np . log ( close_prices / close_prices . shift ( 1 ) )

log_returns = log_returns.dropna ( )

correlation_matrix = log_returns . corr ( )

print ( "Correlation Matrix:" )
print ( correlation_matrix . round ( 2 ) )

plt.figure ( figsize = ( 14 , 7 ) )

sns.heatmap (
    correlation_matrix ,
    annot = True ,
    fmt = ".2g" ,
    cmap = "coolwarm" ,
    vmin = correlation_matrix . to_numpy ( ) . min ( ) ,
    vmax = 1 ,
    cbar = True
)

plt . title ( "Correlation Matrix of Log Returns" )
plt . xticks ( rotation = 0 )
plt . yticks ( rotation = 90 )
plt . tight_layout ( )
plt . show ( )