import yfinance as yf
import pandas as pd
from statsmodels . tsa . stattools import adfuller , kpss

companies = {
    'MSFT': 'Microsoft',
    'ORCL': 'Oracle'
}

results = [ ]

for ticker, company in companies . items ( ) :

    df = yf . Ticker ( ticker ) . history (
        start = '2010-01-01' ,
        end = '2021-01-01' ,
        auto_adjust = False
    )

    prices = df [ 'Close' ] . dropna ( )

    adf_result = adfuller ( prices , autolag = 'AIC' )

    kpss_result = kpss (
        prices ,
        regression = 'c' ,
        nlags = 'auto'
    )

    results . append ( {
        'Company' : company ,
        'ADF Statistic' : adf_result [ 0 ] ,
        'ADF p-value' : adf_result [ 1 ] ,
        'KPSS Statistic': kpss_result [ 0 ] ,
        'KPSS p-value' : kpss_result [ 1 ]
    } )

results_df = pd . DataFrame ( results )

print ( results_df . to_string ( index = False ) )