import numpy as np
import pandas as pd
import matplotlib . pyplot as plt

np . random . seed ( 42 )

num_periods = 50

months = pd . date_range ( start = "2000.01.01" , periods = num_periods , freq="ME" )

trend = np . linspace (  50 ,  120 , num_periods )

amplitude = 15 

seasonality = amplitude * np.sin ( 2 * np.pi * months.month / 12 )

residuals = np . random . normal ( 0 , 3 , num_periods )

passenger_volume = trend + seasonality + residuals

df = pd . DataFrame ( { 'Month' : months , 'Passengers_Thousands' : passenger_volume } )

plt . figure ( figsize = ( 10 , 4.5 ) )

plt . plot ( df [ 'Month' ] ,
        df [ 'Passengers_Thousands' ] ,
        marker = 'o' ,
        linestyle = '-' ,
        color = 'blue' ,
        label = 'Observed Passenger Volume' )

plt . plot ( df [ 'Month' ] ,
        trend ,
        linestyle = '--' ,
        color = 'red' ,
        linewidth = 2 ,
        label = 'Underlying Trend' )

plt . plot ( df [ 'Month' ] ,
        seasonality + trend ,
        linestyle = '--' ,
        color = 'orange' ,
        linewidth = 2 ,
        label = 'Underlying Seasonality' )

plt . plot ( df [ 'Month' ] ,
        residuals ,
        marker = 'o' ,
        linestyle = 'None' ,
        color = 'green' ,
        label = 'Residuals'
        )

plt . axhline ( color = 'black' )

plt . title ('Residuals: Annual Rail Passenger Transport' )
plt . xlabel ( 'Month' )
plt . ylabel ( 'Passengers (in Thousands)' )
plt . legend ( )
plt . grid ( True , linestyle = ':' , alpha = 0.6 )
plt . tight_layout ( )

plt . show ( )