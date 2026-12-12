import yfinance as yf
import numpy as np

ticker = 'MSFT'

data = yf.download (
   ticker ,
   start = '2010-01-01' ,
   end = '2020-12-31' ,
)

data . columns = data . columns . droplevel ( 1 )
print ( data )


