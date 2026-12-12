import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed ( 42 )

def strict_stationarity ( months ) :
    probability = 0.5

    df = pd . DataFrame ( { 'Month' : months , "Probability" : probability } )
    plt . figure ( figsize = ( 15.0 , 4.5 ) )
    plt . plot (  df [ 'Month' ] ,
            df [ 'Probability' ] ,
            marker = 'o' ,
            linestyle = '-' ,
            color = 'green' ,
            label = "Probability" )

    plt . xlabel (  'Month (Time)' , fontsize = 12 )
    plt . ylabel (  'Probability' , fontsize = 12 )
    plt . title (  'Probability in toss coin over time' , fontsize = 15 , pad = 15 )
    
    plt . grid (  True , linestyle = '-' , alpha = 0.6 )
    plt . legend ( )

    plt . xticks ( rotation = 45 )
    plt . tight_layout ( )
    
    plt . show ( )

def weak_stationarity ( ) :
    mean = 0
    std = 1
    num_samples = 1000
    samples = np . random . normal ( mean , std, size = num_samples )

    time_steps = np . arange ( num_samples )

    df = ( { 'Time' : time_steps , 'Value' : samples } )

    plt . figure ( figsize = ( 15.0 , 4.5 ) )
    plt . plot ( df [ 'Time' ] ,
            df [ 'Value' ] ,
            linestyle = '-' ,
            color = 'blue' ,
            label = "White noise" )

    mean_val = df [ 'Value' ] . mean ( )
    std_val = df [ 'Value' ] . std ( )

    plt.plot ( df [ 'Time' ] ,
            np .ones_like ( df [ 'Time' ] ) * mean_val ,
            linewidth = 2 ,
            color = 'tab:red' ,
            label = 'Mean' )

    plt . fill_between ( df [ 'Time' ] ,
            np . ones_like ( df [ 'Time' ] ) * ( mean_val - 1.0 * std_val ) ,
            np . ones_like ( df [ 'Time' ] ) * ( mean_val + 1.0 * std_val ) ,
            color = 'tab:red' , alpha = 0.2 , label = '±1 std' )
                    
    
    plt . xlabel ( 'Time' , fontsize = 12 )
    plt . ylabel ( 'Value' , fontsize = 12 )
    plt . title ( 'White noise' , fontsize = 15 , pad = 15 )

    plt . legend ( )
    plt . grid ( True , linestyle = "--" , alpha = 0.6 )
    plt . show ( )

num_periods = 50

months = pd . date_range ( start = '2000.01.01' , periods = num_periods , freq='ME' )

strict_stationarity ( months )