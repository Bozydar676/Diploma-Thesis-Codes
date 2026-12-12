import yfinance as yf
import numpy as np
import pandas as pd

sum_of_missing = 0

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

for ticker , name in companies . items ( ) :
   data = yf . download (
       ticker ,
       start = '2010-01-01' ,
       end = '2020-12-31' ,
   )

   missing = data . isna ( ) . sum ( ) . sum ( )
   sum_of_missing += missing
   print ( f"{ name }: Missing values = { missing }" )

print ( f"\nTotal number of missing value: { sum_of_missing }" )