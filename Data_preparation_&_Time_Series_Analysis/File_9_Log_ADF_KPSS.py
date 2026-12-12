
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib . pyplot as plt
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

    log_prices = np . log ( prices )

    log_diff = log_prices . diff ( ) . dropna ( )

    # ADF i KPSS na cenach zlogarytmizowanych
    for series_name, series in {
        'Log Prices': log_prices ,
        'Log Differencing': log_diff
    } . items ( ) :

        adf_result = adfuller ( series , autolag = 'AIC' )

        kpss_result = kpss (
            series ,
            regression = 'c' ,
            nlags = 'auto'
        )

        results . append ( {
            'Company': company ,
            'Transformation': series_name ,
            'ADF Statistic': adf_result [ 0 ] ,
            'ADF p-value': adf_result [ 1 ] ,
            'KPSS Statistic': kpss_result [ 0 ] ,
            'KPSS p-value': kpss_result [ 1 ]
        } )

    fig , axes = plt . subplots ( 2 , 1 , figsize = ( 12 , 8 ) )

    axes [ 0 ] . plot (
        log_prices . index ,
        log_prices ,
        color = 'blue' ,
        linewidth = 1.5
    )

    axes [ 0 ] . set_title (
        f'{company} - Logarithmic Stock Prices (2010-2020)'
    )
    axes [ 0 ] . set_xlabel ( 'Year' )
    axes [ 0 ] . set_ylabel ( 'Log Price' )
    axes [ 0 ] . grid ( True )

    axes [ 1 ] . plot (
        log_diff . index ,
        log_diff ,
        color = 'red' ,
        linewidth = 1
    )

    axes [ 1 ] . set_title (
        f'{company} - Logarithmic Differencing (2010-2020)'
    )
    axes [ 1 ] . set_xlabel ( 'Year' )
    axes [ 1 ] . set_ylabel ( 'Log Difference' )
    axes [ 1 ] . grid ( True )

    plt . tight_layout ( )
    plt . show ( )

results_df = pd . DataFrame ( results )

print ( results_df . to_string ( index = False ) )
