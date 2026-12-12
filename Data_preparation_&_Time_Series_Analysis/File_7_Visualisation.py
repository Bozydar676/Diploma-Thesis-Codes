import yfinance as yf
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib . pyplot as plt


companies = {
    'MSFT': 'Microsoft',
    'ORCL': 'Oracle'
}

for ticker , company in companies . items ( ) :

    df = yf . Ticker ( ticker ) . history (
        start = '2010-01-01' ,
        end = '2021-01-01' ,
        auto_adjust = False
    )

    plt . figure ( figsize = ( 12 , 5 ) )

    plt . plot (
        df . index ,
        df [ 'Close' ] ,
        color = 'blue' ,
        linewidth = 1.5 ,
        label = company
    )

    plt . title ( f'{ company } - Stock Prices (2010-2020)' )
    plt . xlabel ( 'Year' )
    plt . ylabel ( 'Stock Price (USD)' )
    plt . legend ( )
    plt . grid ( True )

    plt . show ( )