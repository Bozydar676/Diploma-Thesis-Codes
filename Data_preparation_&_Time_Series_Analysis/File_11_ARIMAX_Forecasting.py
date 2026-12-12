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

P_VALUES = range ( 0 , 6 )
Q_VALUES = range ( 0 , 6 )

companies = {
    'MSFT': 'Microsoft' ,
    'ORCL': 'Oracle'
}

returns = { }

for ticker , company in companies . items ( ) :

    print ( f'Downloading {company} ({ticker})...' , flush = True )

    df = yf . Ticker ( ticker ) . history (
        start = DOWNLOAD_START ,
        end = DOWNLOAD_END_EXCLUSIVE ,
        auto_adjust = False
    )

    if df . empty or 'Close' not in df . columns :
        raise RuntimeError ( f'No price data returned for {company} ({ticker})' )

    prices = df [ 'Close' ] . dropna ( )

    if ( prices <= 0 ) . any ( ) :
        raise ValueError ( f'Non-positive closing prices for {company} ({ticker})' )

    returns [ ticker ] = np . log ( prices ) . diff ( ) * 100

data = pd . concat (
    returns ,
    axis = 1
) . dropna ( )

data [ 'MSFT_lag_1' ] = data [ 'MSFT' ] . shift ( 1 )
data = data . dropna ( )

data = data . loc [ MODEL_START:MODEL_END ] . copy ( )

if data . empty :
    raise RuntimeError ( 'No aligned observations within the modeling period.' )

if not data . index . is_unique :
    raise RuntimeError ( 'Duplicate trading dates were found.' )

dates = data . index

target = data [ 'ORCL' ] . reset_index ( drop = True )

exog = data [ [ 'MSFT_lag_1' ] ] . reset_index ( drop = True )

split = int ( len ( target ) * TRAIN_SHARE )

if split < 100 or len ( target ) - split < 20 :
    raise RuntimeError ( 'Not enough observations for a reliable train/test split.' )

train_y = target . iloc [ :split ]
test_y = target . iloc [ split: ]

train_x = exog . iloc [ :split ]
test_x = exog . iloc [ split: ]

print ( '\nDATA PERIOD' )
print ( f'Full modeling period: {dates[0].date()} to {dates[-1].date()}' )
print ( f'Total observations: {len(data)}' )
print ( f'Training: {dates[0].date()} to {dates[split - 1].date()} ({len(train_y)} days)' )
print ( f'Testing:  {dates[split].date()} to {dates[-1].date()} ({len(test_y)} days)' )

if MODEL_START == '2010-04-01' and MODEL_END == '2020-12-31' :
    if len ( data ) != 2708 :
        print ( 'WARNING: Sample size differs from the previous ARIMA run (2708).' )
        print ( 'Check the downloaded Yahoo Finance data and the data preparation.' )

arima_order = ( 3 , 0 , 4 )

print ( f'\nFitting fixed ARIMA{arima_order} from File 10...' , flush = True )

arima_model = ARIMA (
    train_y ,
    order = arima_order ,
    trend = 'c'
) . fit (
    method_kwargs = { 'maxiter': 1000 }
)

if not arima_model . mle_retvals . get ( 'converged' , False ) :
    print ( 'WARNING: Fixed ARIMA model did not converge.' )

print ( f'ARIMA{arima_order} Train AIC: {arima_model.aic:.4f}' )

if len ( data ) == 2708 and abs ( arima_model . aic - 7873.6798 ) > 0.1 :
    print ( 'WARNING: ARIMA AIC differs from File 10 (7873.6798).' )
    print ( 'Verify price data, sample alignment and optimizer convergence.' )

def select_best_arimax ( y , x ) :

    best_aic = np . inf
    best_order = None
    best_model = None
    candidates = [ ]

    for p in P_VALUES :
        for q in Q_VALUES :

            order = ( p , 0 , q )
            print ( f'Testing ARIMAX{order}' , flush = True )

            try :
                model = ARIMA (
                    y ,
                    exog = x ,
                    order = order ,
                    trend = 'c'
                )

                model_fit = model . fit (
                    method_kwargs = { 'maxiter': 500 }
                )

                if not model_fit . mle_retvals . get ( 'converged' , False ) :
                    continue

                if not np . isfinite ( model_fit . aic ) :
                    continue

                candidates . append ( ( order , model_fit . aic ) )

                if model_fit . aic < best_aic :
                    best_aic = model_fit . aic
                    best_order = order
                    best_model = model_fit

            except ( ValueError , np . linalg . LinAlgError , RuntimeError ) as error :
                print ( f'Skipped ARIMAX{order}: {error}' )

    if best_model is None :
        raise RuntimeError ( 'No converged ARIMAX model found.' )

    candidates . sort ( key = lambda item: item [ 1 ] )

    print ( f'\nBest ARIMAX Order: {best_order}' )
    print ( f'Best ARIMAX AIC: {best_aic:.4f}' )
    print ( '\nARIMAX Parameters:' )
    print ( best_model . params )
    print ( '\nTop 5 ARIMAX Models by AIC:' )

    for order , aic in candidates [ :5 ] :
        print ( f'ARIMAX{order}: {aic:.4f}' )

    return best_model , best_order


arimax_model , arimax_order = select_best_arimax (
    train_y ,
    train_x
)

print ( '\nMicrosoft Lagged-Return Coefficient:' )
print ( f"Beta: {arimax_model . params . get ( 'MSFT_lag_1' , np . nan ):.6f}" )
print ( f"P-value: {arimax_model . pvalues . get ( 'MSFT_lag_1' , np . nan ):.6g}" )

arima_updated = arima_model . append (
    test_y ,
    refit = False
)

arimax_updated = arimax_model . append (
    test_y ,
    exog = test_x ,
    refit = False
)

pred_arima = arima_updated . get_prediction (
    start = split ,
    end = len ( target ) - 1 ,
    dynamic = False
) . predicted_mean

pred_arimax = arimax_updated . get_prediction (
    start = split ,
    end = len ( target ) - 1 ,
    dynamic = False
) . predicted_mean

actual = test_y . to_numpy ( )
arima_predictions = pred_arima . to_numpy ( )
arimax_predictions = pred_arimax . to_numpy ( )
zero_predictions = np . zeros_like ( actual )


def calculate_metrics ( actual_values , predictions ) :

    rmse = np . sqrt (
        np . mean ( ( actual_values - predictions ) ** 2 )
    )

    mae = np . mean (
        np . abs ( actual_values - predictions )
    )

    return rmse , mae


rmse_arima , mae_arima = calculate_metrics ( actual , arima_predictions )
rmse_arimax , mae_arimax = calculate_metrics ( actual , arimax_predictions )
rmse_zero , mae_zero = calculate_metrics ( actual , zero_predictions )

improvement_rmse = ( ( rmse_arima - rmse_arimax ) / rmse_arima ) * 100
improvement_mae = ( ( mae_arima - mae_arimax ) / mae_arima ) * 100
improvement_zero_rmse = ( ( rmse_zero - rmse_arimax ) / rmse_zero ) * 100
improvement_zero_mae = ( ( mae_zero - mae_arimax ) / mae_zero ) * 100

print ( '\nARIMAX PREDICTION STATISTICS' )
print ( f'Average ARIMAX Prediction: {np.mean(arimax_predictions):.6f}%' )
print ( f'Min ARIMAX Prediction: {np.min(arimax_predictions):.6f}%' )
print ( f'Max ARIMAX Prediction: {np.max(arimax_predictions):.6f}%' )

results = pd . DataFrame ( {
    'Model': [ 'ARIMA' , 'ARIMAX' , 'Zero-Return' ] ,
    'Order': [ str ( arima_order ) , str ( arimax_order ) , '-' ] ,
    'RMSE': [ rmse_arima , rmse_arimax , rmse_zero ] ,
    'MAE': [ mae_arima , mae_arimax , mae_zero ] ,
    'Train AIC': [ arima_model . aic , arimax_model . aic , np . nan ]
} )

print ( '\nFORECAST COMPARISON - APRIL 2010 TO DECEMBER 2020' )
print ( results . to_string ( index = False ) )
print ( f'\nARIMAX RMSE Improvement over ARIMA: {improvement_rmse:.3f}%' )
print ( f'ARIMAX MAE Improvement over ARIMA: {improvement_mae:.3f}%' )
print ( f'ARIMAX RMSE Improvement over Zero Return: {improvement_zero_rmse:.3f}%' )
print ( f'ARIMAX MAE Improvement over Zero Return: {improvement_zero_mae:.3f}%' )

predictions = pd . DataFrame ( {
    'Date': dates [ split: ] ,
    'Actual_ORCL': actual ,
    'ARIMA_Prediction': arima_predictions ,
    'ARIMAX_Prediction': arimax_predictions ,
    'Zero_Return_Prediction': zero_predictions ,
    'MSFT_Lag_1': test_x [ 'MSFT_lag_1' ] . to_numpy ( )
} )

output_dir = Path ( __file__ ) . resolve ( ) . parent

predictions_path = output_dir / 'ARIMA_ARIMAX_Test_Predictions.csv'
metrics_path = output_dir / 'ARIMA_ARIMAX_Comparison.csv'

predictions . to_csv ( predictions_path , index = False )
results . to_csv ( metrics_path , index = False )

print ( f'\nPredictions saved to: {predictions_path}' )
print ( f'Metrics saved to: {metrics_path}' )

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
    arima_predictions ,
    color = 'red' ,
    linewidth = 1 ,
    alpha = 0.8 ,
    label = f'ARIMA{arima_order}'
)

plt . plot (
    dates [ split: ] ,
    arimax_predictions ,
    color = 'green' ,
    linewidth = 1 ,
    alpha = 0.8 ,
    label = f'ARIMAX{arimax_order}'
)

plt . axhline (
    y = 0 ,
    color = 'gray' ,
    linestyle = '--' ,
    linewidth = 1 ,
    label = 'Zero-Return Baseline'
)

plt . title ( 'Oracle - ARIMA vs ARIMAX One-Step-Ahead Forecasts (Test Period)' )
plt . xlabel ( 'Date' )
plt . ylabel ( 'Logarithmic Returns (%)' )
plt . legend ( )
plt . grid ( True )
plt . tight_layout ( )

plot_path = output_dir / 'ARIMA_ARIMAX_Forecasts.png'
plt . savefig ( plot_path , dpi = 180 )
print ( f'Forecast plot saved to: {plot_path}' )

plt . show ( )
