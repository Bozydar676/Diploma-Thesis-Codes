import yfinance as yf
import numpy as np
import pandas as pd

data = yf.download (
   'MSFT' ,
   start = '2010-01-01' ,
   end = '2020-12-31' ,
)

data [ 'Log_Returns' ] = np . log ( data [ 'Close' ] / data [ 'Close' ] . shift ( 1 ) )
data . columns = data . columns . droplevel ( 1 )

print ( f"Microsoft - first 5 log returns:" )
print ( data [ [ 'Close' , 'Log_Returns' ] ] . head ( ) )
