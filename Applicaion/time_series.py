import warnings
import numpy as np
import pandas as pd
from statsmodels . tsa . arima . model import ARIMA
from statsmodels . tsa . api import VAR

def make_returns ( prices , target , predictor=None ):
    y = np . log ( prices[f"{target}_Close"] ) . diff ( ) * 100
    data = pd . DataFrame ( {target: y} )
    if predictor:
        x = np . log ( prices[f"{predictor}_Close"] ) . diff ( ) * 100
        data[predictor] = x
        data = data . dropna ( )
        data["Predictor_lag1"] = data[predictor] . shift ( 1 )
    return data . dropna ( )

def run_arima ( train , test , target , predictor=None , manual=None , max_order=2 ):
    """Select p/q on training AIC; each test forecast sees only earlier returns."""
    y_train = train[target] . reset_index ( drop=True )
    y_test = test[target] . reset_index ( drop=True )
    x_train = train[["Predictor_lag1"]] . reset_index ( drop=True ) if predictor else None
    x_test = test[["Predictor_lag1"]] . reset_index ( drop=True ) if predictor else None

    y_test . index = pd . RangeIndex ( len ( y_train ) , len ( y_train ) + len ( y_test ) )
    if x_test is not None:
        x_test . index = y_test . index
    orders = [manual] if manual else [
        ( p , q ) for p in range ( max_order + 1 ) for q in range ( max_order + 1 )
    ]
    best = None
    best_order = None
    for p , q in orders:
        try:
            with warnings . catch_warnings ( ):
                warnings . simplefilter ( "ignore" )
                fit = ARIMA (
                    y_train , exog=x_train , order=(p , 0 , q) , trend="c"
                ) . fit ( method_kwargs={"maxiter": 300} )
            if not fit . mle_retvals . get ( "converged" , False ):
                continue
            if np . isfinite ( fit . aic ) and ( best is None or fit . aic < best . aic ):
                best , best_order = fit , ( p , 0 , q )
        except ( ValueError , RuntimeError , np . linalg . LinAlgError ):
            continue
    if best is None:
        raise ValueError ( "No ARIMA configuration converged. Try lower orders." )

    with warnings . catch_warnings ( ):
        warnings . simplefilter ( "ignore" )
        full = best . append ( y_test , exog=x_test , refit=False )
        forecast = full . get_prediction (
            start=len ( y_train ) , end=len ( y_train ) + len ( y_test ) - 1 ,
            dynamic=False
        ) . predicted_mean
    name = "ARIMAX" if predictor else "ARIMA"
    return pd . Series ( forecast . to_numpy ( ) , index=test . index ) , {
        "Model": f"{name}{best_order}" , "Training AIC": round ( float ( best . aic ) , 4 )
    }


def run_var ( train , test , target , predictor , max_lag=5 ):
    """One-step forecasts with previous real observations added sequentially."""
    columns = [predictor , target]
    history = train[columns] . reset_index ( drop=True )
    with warnings . catch_warnings ( ):
        warnings . simplefilter ( "ignore" )
        selector = VAR ( history ) . select_order ( maxlags=max_lag , trend="c" )
        lag = int ( selector . selected_orders["aic"] )
        fit = VAR ( history ) . fit ( lag , trend="c" )
    predictions = []
    for row in test[columns] . to_numpy ( ):
        if lag == 0:
            prediction = fit . intercept[1]
        else:
            prediction = fit . forecast ( history . to_numpy ( )[-lag:] , 1 )[0 , 1]
        predictions . append ( prediction )
        history . loc[len ( history )] = row
    return pd . Series ( predictions , index=test . index ) , {"Model": f"VAR({lag})"}
