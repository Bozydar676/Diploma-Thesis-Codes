import numpy as np
import pandas as pd
from sklearn . ensemble import RandomForestRegressor
from sklearn . feature_selection import SelectFromModel
from sklearn . linear_model import Ridge
from sklearn . model_selection import GridSearchCV , RandomizedSearchCV , TimeSeriesSplit
from sklearn . pipeline import Pipeline
from sklearn . preprocessing import StandardScaler
from xgboost import XGBRegressor

ONE_COMPANY = [
    "Return_X_lag1" , "VolumeLog_X_lag1" , "Interaction_X" ,
    "Vol_YZ_X_lag1" , "Abnormal_Vol_X_lag1" , "RSI_X_lag1" ,
    "MACD_Hist_X_lag1" , "Cum5_X_lag1" , "Cum20_X_lag1" ,
    "Cum60_X_lag1" , "VolRatio_X_5_20_lag1" , "VolRatio_X_20_60_lag1"
]

TWO_COMPANIES = [
    "Return_X_lag1" , "Return_Y_lag1" ,
    "VolumeLog_X_lag1" , "VolumeLog_Y_lag1" ,
    "Interaction_X" , "Interaction_Y" ,
    "Vol_YZ_X_lag1" , "Vol_YZ_Y_lag1" ,
    "Abnormal_Vol_X_lag1" , "Abnormal_Vol_Y_lag1" ,
    "Spread_ZScore_lag1" , "ZScore_Change_lag1" ,
    "RSI_X_lag1" , "MACD_Hist_X_lag1" ,
    "Cum5_X_lag1" , "Cum20_X_lag1" , "Cum60_X_lag1" ,
    "Cum5_Y_lag1" , "Cum20_Y_lag1" , "Cum60_Y_lag1" ,
    "VolRatio_X_5_20_lag1" , "VolRatio_X_20_60_lag1" ,
    "VolRatio_Y_5_20_lag1" , "VolRatio_Y_20_60_lag1" ,
    "RSI_Y_lag1" , "MACD_Hist_Y_lag1"
]

def add_indicators ( data , suffix ):
    """Calculate lagged price, volume, volatility and momentum indicators."""
    close = data[f"Close_{suffix}"]
    high = data[f"High_{suffix}"]
    low = data[f"Low_{suffix}"]
    opening = data[f"Open_{suffix}"]
    volume = data[f"Volume_{suffix}"]

    returns = np . log ( close / close . shift ( 1 ) )
    volume_change = np . log ( volume / volume . shift ( 1 ) )
    data[f"Return_{suffix}"] = returns
    data[f"Return_{suffix}_lag1"] = returns . shift ( 1 )
    data[f"VolumeLog_{suffix}_lag1"] = volume_change . shift ( 1 )
    data[f"Interaction_{suffix}"] = returns . shift ( 1 ) * volume_change . shift ( 1 )
    data[f"Abnormal_Vol_{suffix}_lag1"] = np . log (
        volume / volume . rolling ( 20 ) . mean ( )
    ) . shift ( 1 )

    overnight = np . log ( opening / close . shift ( 1 ) ) . rolling ( 20 ) . var ( )
    day = np . log ( close / opening )
    day_variance = day . rolling ( 20 ) . var ( )
    up = np . log ( high / opening )
    down = np . log ( low / opening )
    rs = ( up * ( up - day ) + down * ( down - day ) ) . rolling ( 20 ) . mean ( )
    weight = 0.34 / ( 1.34 + 21 / 19 )
    yang_zhang = np . sqrt ( ( overnight + weight * day_variance + ( 1 - weight ) * rs ) * 252 ) * 100
    data[f"Vol_YZ_{suffix}_lag1"] = yang_zhang . shift ( 1 )

    change = close . diff ( )
    gains = change . clip ( lower=0 ) . rolling ( 14 ) . mean ( )
    losses = ( -change . clip ( upper=0 ) ) . rolling ( 14 ) . mean ( )
    data[f"RSI_{suffix}_lag1"] = ( 100 - 100 / ( 1 + gains / losses ) ) . shift ( 1 )

    macd = close . ewm ( span=12 , adjust=False ) . mean ( ) - close . ewm ( span=26 , adjust=False ) . mean ( )
    macd_hist = macd - macd . ewm ( span=9 , adjust=False ) . mean ( )
    data[f"MACD_Hist_{suffix}_lag1"] = macd_hist . shift ( 1 )

    for days in ( 5 , 20 , 60 ):
        data[f"Cum{days}_{suffix}_lag1"] = returns . rolling ( days ) . sum ( ) . shift ( 1 )
    std5 = returns . rolling ( 5 ) . std ( )
    std20 = returns . rolling ( 20 ) . std ( )
    std60 = returns . rolling ( 60 ) . std ( )
    data[f"VolRatio_{suffix}_5_20_lag1"] = np . log ( std5 / std20 ) . shift ( 1 )
    data[f"VolRatio_{suffix}_20_60_lag1"] = np . log ( std20 / std60 ) . shift ( 1 )


def make_features ( prices , target , predictor=None ):
    """In target-only mode, X and Y refer to the SAME company."""
    source = predictor or target
    data = pd . DataFrame ( index=prices . index )
    for suffix , ticker in [ ( "X" , source ) , ( "Y" , target ) ]:
        for field in ["Open" , "High" , "Low" , "Close" , "Volume"]:
            data[f"{field}_{suffix}"] = prices[f"{ticker}_{field}"]

    add_indicators ( data , "X" )
    features = ONE_COMPANY
    if predictor:
        add_indicators ( data , "Y" )
        log_x = np . log ( data["Close_X"] )
        log_y = np . log ( data["Close_Y"] )
        beta = log_y . rolling ( 20 ) . cov ( log_x ) / log_x . rolling ( 20 ) . var ( )
        alpha = log_y . rolling ( 20 ) . mean ( ) - beta * log_x . rolling ( 20 ) . mean ( )
        spread = log_y - ( alpha + beta * log_x )
        zscore = ( spread - spread . rolling ( 20 ) . mean ( ) ) / spread . rolling ( 20 ) . std ( )
        data["Spread_ZScore_lag1"] = zscore . shift ( 1 )
        data["ZScore_Change_lag1"] = zscore . diff ( ) . shift ( 1 )
        features = TWO_COMPANIES
    else:
        data["Return_Y"] = np . log ( data["Close_Y"] / data["Close_Y"] . shift ( 1 ) )

    data = data . replace ( [np . inf , -np . inf] , np . nan )
    return data[features + ["Return_Y"]] . dropna ( ) , features


def run_ml ( train , test , features , method , iterations=5 ):
    """Fit with time-series cross-validation using only training observations."""
    x_train = train[features]
    y_train = train["Return_Y"]
    x_test = test[features]
    cv = TimeSeriesSplit ( n_splits=5 )

    if method == "Linear Regression":
        pipeline = Pipeline ( [
            ( "scaler" , StandardScaler ( ) ) , ( "model" , Ridge ( ) )
        ] )
        search = GridSearchCV (
            pipeline , {"model__alpha": np . logspace ( -2 , 5 , 50 )} ,
            cv=cv , scoring="neg_mean_squared_error" , n_jobs=1
        )
    else:
        if method == "Random Forest":
            starter = RandomForestRegressor (
                n_estimators=100 , max_depth=3 , random_state=42 , n_jobs=1
            )
            regressor = RandomForestRegressor ( random_state=42 , n_jobs=1 )
            parameters = {
                "model__n_estimators": [100 , 200 , 300 , 400] ,
                "model__max_depth": [2 , 3 , 4 , 5] ,
                "model__min_samples_leaf": [2 , 3 , 4 , 5 , 6 , 7 , 8 , 9 , 10] ,
                "model__max_features": ["sqrt" , "log2" , 0.3 , 0.5 , 0.7 , 0.9]
            }
        else:
            starter = XGBRegressor (
                n_estimators=200 , max_depth=3 , learning_rate=0.005 ,
                objective="reg:squarederror" , tree_method="hist" , random_state=42 , n_jobs=1
            )
            regressor = XGBRegressor (
                objective="reg:squarederror" , tree_method="hist" , random_state=42 , n_jobs=1
            )
            parameters = {
                "model__n_estimators": [100 , 200 , 300 , 400] if len ( features ) == 26 else [100 , 200 , 250 , 300 , 400] ,
                "model__max_depth": [2 , 3 , 4 , 5] ,
                "model__learning_rate": [0.005 , 0.0075 , 0.01 , 0.02 , 0.05 , 0.1] ,
                "model__subsample": [0.3 , 0.4 , 0.5 , 0.6 , 0.7 , 0.8 , 0.9 , 1.0] ,
                "model__colsample_bytree": [0.5 , 0.7 , 0.8 , 0.9 , 1.0]
            }
        pipeline = Pipeline ( [
            ( "selector" , SelectFromModel ( starter , threshold="mean" ) ) ,
            ( "model" , regressor )
        ] )
        search = RandomizedSearchCV (
            pipeline , parameters , n_iter=iterations , cv=cv ,
            scoring="neg_mean_squared_error" , random_state=42 , n_jobs=1
        )

    search . fit ( x_train , y_train )
    prediction = search . predict ( x_test ) * 100
    actual = test["Return_Y"] * 100
    baseline = float ( y_train . mean ( ) * 100 )
    chosen_features = features
    if method != "Linear Regression":
        selector = search . best_estimator_ . named_steps["selector"]
        chosen_features = list ( x_train . columns[selector . get_support ( )] )
    details = {
        "Model": method , "Features": len ( features ) ,
        "Selected features": chosen_features ,
        "Best parameters": str ( search . best_params_ ) ,
        "CV MSE": round ( -float ( search . best_score_ ) , 8 )
    }
    return pd . Series ( prediction , index=test . index ) , actual , baseline , details
