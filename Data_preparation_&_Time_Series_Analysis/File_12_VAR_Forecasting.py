from pathlib import Path

import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib . pyplot as plt

from statsmodels . tsa . api import VAR

DOWNLOAD_START = '2010-01-01'
DOWNLOAD_END_EXCLUSIVE = '2021-01-01'

MODEL_START = '2010-04-01'
MODEL_END = '2020-12-31'

TRAIN_SHARE = 0.80
MAX_LAG = 10

companies = {
    'MSFT': 'Microsoft' ,
    'ORCL': 'Oracle'
}


def calculate_metrics ( actual_values , predicted_values ) :

    actual_values = np . asarray ( actual_values , dtype = float )
    predicted_values = np . asarray ( predicted_values , dtype = float )

    rmse = np . sqrt (
        np . mean ( ( actual_values - predicted_values ) ** 2 )
    )

    mae = np . mean (
        np . abs ( actual_values - predicted_values )
    )

    return rmse , mae


def main ( ) :

    returns = { }

    for ticker , company in companies . items ( ) :

        print ( f'Downloading {company} ({ticker})...' , flush = True )

        df = yf . Ticker ( ticker ) . history (
            start = DOWNLOAD_START ,
            end = DOWNLOAD_END_EXCLUSIVE ,
            auto_adjust = False
        )

        if df . empty or 'Close' not in df . columns :
            raise RuntimeError (
                f'No closing-price data returned for {company} ({ticker})'
            )

        prices = df [ 'Close' ] . dropna ( ) . copy ( )

        prices . index = pd . to_datetime ( prices . index ) . tz_localize ( None ) . normalize ( )

        if ( prices <= 0 ) . any ( ) :
            raise ValueError ( f'Non-positive price detected for {ticker}' )

        returns [ ticker ] = np . log ( prices ) . diff ( ) * 100

    data = pd . concat ( returns , axis = 1 ) . dropna ( )

    data [ 'MSFT_lag_1' ] = data [ 'MSFT' ] . shift ( 1 )
    data = data . dropna ( )

    data = data . loc [ MODEL_START:MODEL_END ] . copy ( )
    data = data [ [ 'MSFT' , 'ORCL' ] ]

    if data . empty :
        raise ValueError ( 'No aligned observations in the requested modeling period.' )

    split = int ( len ( data ) * TRAIN_SHARE )

    if split <= MAX_LAG + 2 or len ( data ) - split < 1 :
        raise ValueError ( 'Not enough data for VAR model selection and evaluation.' )

    train = data . iloc [ :split ] . copy ( )
    test = data . iloc [ split: ] . copy ( )

    print ( '\nDATA PERIOD' )
    print ( f'Full modeling period: {data.index[0].date()} to {data.index[-1].date()}' )
    print ( f'Total observations: {len(data)}' )
    print (
        f'Training: {train.index[0].date()} to '
        f'{train.index[-1].date()} ({len(train)} days)'
    )
    print (
        f'Testing:  {test.index[0].date()} to '
        f'{test.index[-1].date()} ({len(test)} days)'
    )

    if ( len(data) , len(train) , len(test) ) != ( 2708 , 2166 , 542 ) :
        print (
            '\nWARNING: Observation counts differ from File 10 and File 11 '
            '(expected 2708 total, 2166 training, 542 testing). '
            'Check downloaded prices and alignment before comparing results.'
        )

    print ( '\nSelecting VAR lag order using training AIC...' , flush = True )

    lag_selection = VAR ( train ) . select_order (
        maxlags = MAX_LAG ,
        trend = 'c'
    )

    print ( '\nVAR LAG SELECTION' )
    print ( lag_selection . summary ( ) )

    best_lag = lag_selection . selected_orders . get ( 'aic' )

    if best_lag is None :
        raise RuntimeError ( 'AIC did not return a valid VAR lag order.' )

    best_lag = int ( best_lag )
    best_model = VAR ( train ) . fit (
        best_lag ,
        trend = 'c'
    )

    print ( f'\nBest VAR Lag: {best_lag}' )
    print ( f'Fitted VAR AIC: {best_model.aic:.6f}' )
    print ( '\nOracle Equation Coefficients:' )
    print ( best_model . params [ 'ORCL' ] )

    if best_lag > 0 :
        print ( f'\nVAR Stable: {best_model.is_stable()}' )
        print ( '\nOracle Equation P-values:' )
        print ( best_model . pvalues [ 'ORCL' ] )

        granger_test = best_model . test_causality (
            caused = 'ORCL' ,
            causing = [ 'MSFT' ] ,
            kind = 'f'
        )

        print (
            f'\nMSFT -> ORCL Granger p-value (training): '
            f'{granger_test.pvalue:.6f}'
        )

    else :
        print (
            '\nVAR(0) selected: forecasts equal the estimated training '
            'means. No lagged MSFT coefficients or Granger test are available.'
        )

    history_values = train . to_numpy ( copy = True )
    predictions = [ ]

    for i in range ( len ( test ) ) :

        if best_lag == 0 :
            forecast_values = best_model . intercept . copy ( )
        else :
            forecast_values = best_model . forecast (
                history_values [ -best_lag: ] ,
                steps = 1
            ) [ 0 ]

        predictions . append ( forecast_values )

        history_values = np . vstack (
            [ history_values , test . iloc [ i ] . to_numpy ( dtype = float ) ]
        )

    predictions = np . asarray ( predictions , dtype = float )

    oracle_index = data . columns . get_loc ( 'ORCL' )
    msft_index = data . columns . get_loc ( 'MSFT' )

    actual = test [ 'ORCL' ] . to_numpy ( )
    forecast = predictions [ : , oracle_index ]
    zero_forecast = np . zeros_like ( actual )

    rmse , mae = calculate_metrics ( actual , forecast )
    baseline_rmse , baseline_mae = calculate_metrics ( actual , zero_forecast )

    rmse_improvement = (
        ( baseline_rmse - rmse ) / baseline_rmse
    ) * 100

    mae_improvement = (
        ( baseline_mae - mae ) / baseline_mae
    ) * 100

    direction_accuracy = np . mean (
        np . sign ( actual ) == np . sign ( forecast )
    ) * 100

    results = pd . DataFrame ( {
        'Model': [ f'VAR({best_lag})' , 'Zero-Return' ] ,
        'RMSE': [ rmse , baseline_rmse ] ,
        'MAE': [ mae , baseline_mae ]
    } )

    print ( '\nFORECAST COMPARISON - APRIL 2010 TO DECEMBER 2020' )
    print ( results . to_string ( index = False ) )
    print ( f'\nVAR RMSE Improvement over Zero-Return: {rmse_improvement:.3f}%' )
    print ( f'VAR MAE Improvement over Zero-Return: {mae_improvement:.3f}%' )
    print ( f'VAR Directional Accuracy: {direction_accuracy:.2f}%' )

    forecast_results = pd . DataFrame ( {
        'Date': test . index . strftime ( '%Y-%m-%d' ) ,
        'Actual_ORCL': actual ,
        'VAR_Predicted_ORCL': forecast ,
        'Actual_MSFT': test [ 'MSFT' ] . to_numpy ( ) ,
        'VAR_Predicted_MSFT': predictions [ : , msft_index ] ,
        'Zero_Return': zero_forecast
    } )

    output_folder = Path ( __file__ ) . resolve ( ) . parent
    predictions_path = output_folder / 'VAR_predictions.csv'
    metrics_path = output_folder / 'VAR_Comparison.csv'
    plot_path = output_folder / 'VAR_Forecasts.png'

    forecast_results . to_csv ( predictions_path , index = False )
    results . to_csv ( metrics_path , index = False )

    plt . figure ( figsize = ( 14 , 6 ) )

    plt . plot (
        test . index ,
        actual ,
        color = 'blue' ,
        linewidth = 1 ,
        label = 'Actual Oracle Returns'
    )

    plt . plot (
        test . index ,
        forecast ,
        color = 'red' ,
        linewidth = 1 ,
        alpha = 0.8 ,
        label = f'VAR({best_lag}) Predictions'
    )

    plt . axhline (
        y = 0 ,
        color = 'gray' ,
        linewidth = 1 ,
        linestyle = '--' ,
        label = 'Zero-Return Benchmark'
    )

    plt . title (
        f'Oracle - VAR({best_lag}) One-Step-Ahead Forecasting '
        '(Test Period: 2018-2020)'
    )
    plt . xlabel ( 'Date' )
    plt . ylabel ( 'Logarithmic Returns (%)' )
    plt . legend ( )
    plt . grid ( True )
    plt . tight_layout ( )
    plt . savefig ( plot_path , dpi = 200 , bbox_inches = 'tight' )

    print ( f'\nPredictions saved to: {predictions_path}' )
    print ( f'Metrics saved to: {metrics_path}' )
    print ( f'Forecast plot saved to: {plot_path}' )

    plt . show ( )


if __name__ == '__main__' :
    main ( )
