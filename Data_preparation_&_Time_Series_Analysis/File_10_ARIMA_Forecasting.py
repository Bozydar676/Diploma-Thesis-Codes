from pathlib import Path

import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib . pyplot as plt

from statsmodels . tsa . arima . model import ARIMA

DOWNLOAD_START = '2010-01-01'
DOWNLOAD_END_EXCLUSIVE = '2021-01-01'
MODEL_START = '2010-04-01'
MODEL_END = '2020-12-31'
TRAIN_SHARE = 0.80

returns = { }

for ticker in [ 'MSFT' , 'ORCL' ] :

    df = yf . Ticker ( ticker ) . history (
        start = DOWNLOAD_START ,
        end = DOWNLOAD_END_EXCLUSIVE ,
        auto_adjust = False
    )

    if df . empty or 'Close' not in df . columns :
        raise RuntimeError ( f'No closing-price data downloaded for {ticker}.' )

    prices = df [ 'Close' ] . dropna ( )

    if ( prices <= 0 ) . any ( ) :
        raise ValueError ( f'Non-positive closing price found for {ticker}.' )

    returns [ ticker ] = (
        np . log ( prices ) . diff ( ) * 100
    )

data = pd . concat (
    returns ,
    axis = 1
) . dropna ( )

data [ 'MSFT_lag_1' ] = data [ 'MSFT' ] . shift ( 1 )

data = data . dropna ( )

data = data . loc [ MODEL_START:MODEL_END ] . copy ( )

if data . empty :
    raise RuntimeError ( 'No aligned observations in the selected modeling period.' )

dates = data . index

series = data [ 'ORCL' ] . reset_index (
    drop = True
)

split = int ( len ( series ) * TRAIN_SHARE )

if split < 30 or len ( series ) - split < 10 :
    raise ValueError ( 'Not enough observations for the train/test split.' )

train = series . iloc [ :split ]
test = series . iloc [ split: ]

print ( '\nDATA PERIOD' )
print ( f'Full modeling period: {dates[0].date()} to {dates[-1].date()}' )
print ( f'Total observations: {len(series)}' )

print (
    f'Training: {dates[0].date()} to '
    f'{dates[split - 1].date()} ({len(train)} days)'
)

print (
    f'Testing: {dates[split].date()} to '
    f'{dates[-1].date()} ({len(test)} days)'
)


best_aic = np . inf
best_order = None
best_model = None

results_aic = [ ]

for p in range ( 0 , 6 ) :

    for q in range ( 0 , 6 ) :

        order = ( p , 0 , q )

        print ( f'Testing ARIMA{order}' , flush = True )

        try :

            model = ARIMA (
                train ,
                order = order ,
                trend = 'c'
            )

            model_fit = model . fit (
                method_kwargs = { 'maxiter': 1000 }
            )

            if not model_fit . mle_retvals . get (
                'converged' , False
            ) :
                continue

            if not np . isfinite ( model_fit . aic ) :
                continue

            results_aic . append (
                ( order , model_fit . aic )
            )

            if model_fit . aic < best_aic :

                best_aic = model_fit . aic
                best_order = order
                best_model = model_fit

        except (
            ValueError ,
            np . linalg . LinAlgError
        ) :
            continue

if best_model is None :
    raise RuntimeError (
        'No valid ARIMA model found'
    )

print ( f'\nBest ARIMA Order: {best_order}' )
print ( f'Best ARIMA AIC: {best_aic:.4f}' )

print ( '\nARIMA Parameters:' )
print ( best_model . params )

print ( '\nTop 5 ARIMA Models by AIC:' )

for order , aic in sorted (
    results_aic ,
    key = lambda x : x [ 1 ]
) [ :5 ] :

    print ( f'ARIMA{order}: {aic:.4f}' )

updated_model = best_model . append (
    test ,
    refit = False
)

prediction = updated_model . get_prediction (
    start = split ,
    end = len ( series ) - 1 ,
    dynamic = False
)

predicted = prediction . predi

print (
    f'\nAverage Prediction: '
    f'{predicted.mean():.6f}'
)

print (
    f'Min Prediction: '
    f'{predicted.min():.6f}'
)

print (
    f'Max Prediction: '
    f'{predicted.max():.6f}'
)

actual = test . to_numpy ( )
forecast = predicted . to_numpy ( )

rmse = np . sqrt (
    np . mean ( ( actual - forecast ) ** 2 )
)

mae = np . mean (
    np . abs ( actual - forecast )
)

baseline_rmse = np . sqrt (
    np . mean ( actual ** 2 )
)

baseline_mae = np . mean (
    np . abs ( actual )
)

rmse_improvement = (
    ( baseline_rmse - rmse ) / baseline_rmse
) * 100

mae_improvement = (
    ( baseline_mae - mae ) / baseline_mae
) * 100

print ( '\nFORECAST EVALUATION' )
print ( f'ARIMA RMSE: {rmse:.6f}' )
print ( f'ARIMA MAE: {mae:.6f}' )

print (
    f'Zero-Return RMSE: {baseline_rmse:.6f}'
)

print (
    f'Zero-Return MAE: {baseline_mae:.6f}'
)

print (
    f'RMSE Improvement: {rmse_improvement:.3f}%'
)

print (
    f'MAE Improvement: {mae_improvement:.3f}%'
)


# Save Predictions
results = pd . DataFrame ( {
    'Date': dates [ split: ] ,
    'Actual': actual ,
    'ARIMA_Predicted': forecast ,
    'Zero_Return': np . zeros ( len ( actual ) )
} )

output_path = Path ( __file__ ) . resolve ( ) . parent / 'ARIMA_predictions.csv'

results . to_csv (
    output_path ,
    index = False
)

print ( f'\nPredictions saved to: {output_path}' )

plt . figure ( figsize = ( 14 , 6 ) )

plt . plot (
    dates [ split: ] ,
    actual ,
    color = 'blue' ,
    linewidth = 1 ,
    label = 'Actual Oracle Returns'
)

plt . plot (
    dates [ split: ] ,
    forecast ,
    color = 'red' ,
    linewidth = 1 ,
    alpha = 0.8 ,
    label = f'ARIMA{best_order} Predictions'
)

plt . axhline (
    y = 0 ,
    color = 'gray' ,
    linestyle = '--' ,
    linewidth = 1 ,
    label = 'Zero-Return Baseline'
)

plt . title (
    'Oracle - ARIMA One-Step-Ahead Forecasting '
    f'(Test Period {dates[split].date()} to {dates[-1].date()})'
)

plt . xlabel ( 'Date' )
plt . ylabel ( 'Logarithmic Returns (%)' )

plt . legend ( )
plt . grid ( True )

plt . tight_layout ( )
plt . show ( )
