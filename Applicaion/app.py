from datetime import date
import numpy as np
import pandas as pd
import streamlit as st
from statsmodels.tsa.stattools import grangercausalitytests

from data import load_yahoo , load_csv , validate , split
from time_series import make_returns , run_arima , run_var
from machine_learning import make_features , run_ml

COMPANIES = {
    "Apple (AAPL)": "AAPL" ,
    "AMD (AMD)": "AMD" ,
    "Amazon (AMZN)": "AMZN" ,
    "Microsoft (MSFT)": "MSFT" ,
    "NVIDIA (NVDA)": "NVDA" ,
    "Tesla (TSLA)": "TSLA" ,
    "IBM (IBM)": "IBM" ,
    "Oracle (ORCL)": "ORCL" ,
    "Salesforce (CRM)": "CRM"
}


def select_ticker ( label , default , key ):
    options = list ( COMPANIES ) + ["Individual ticker"]
    selected = st . selectbox ( label , options , index=options . index ( default ) , key=key )
    if selected == "Individual ticker":
        ticker = st . text_input (
            f"Enter {label . lower()}" , placeholder="e.g. GOOGL" , key=f"{key}_custom"
        )
        return ticker . strip ( ) . upper ( )
    return COMPANIES[selected]


st . set_page_config ( page_title="JMForecasting" , layout="wide" )
st . title ( "JMForecasting" )
st . caption ( "Historical stock-return forecasting and model evaluation" )

with st . sidebar:
    st . header ( "Experiment settings" )
    method = st . selectbox ( "Model" , [
        "ARIMA" , "ARIMAX" , "VAR" ,
        "Linear Regression" , "Random Forest" , "XGBoost"
    ] )
    target = select_ticker ( "Target ticker" , "Oracle (ORCL)" , "target_ticker" )
    is_ml = method in ["Linear Regression" , "Random Forest" , "XGBoost"]
    if is_ml:
        ml_mode = st . radio ( "ML input" , ["Target only" , "Target and predictor"] )
        needs_predictor = ml_mode == "Target and predictor"
    else:
        needs_predictor = method in ["ARIMAX" , "VAR"]
    predictor = select_ticker ( "Predictor ticker" , "Microsoft (MSFT)" , "predictor_ticker" ) if needs_predictor else None

    source = st . selectbox ( "Data source" , ["Yahoo Finance" , "Demo CSV" , "Upload CSV"] )
    if source == "Yahoo Finance":
        start = st . date_input ( "Start date" , value=date ( 2010 , 1 , 1 ) )
        end = st . date_input ( "End date" , value=date ( 2020 , 12 , 31 ) )
    elif source == "Demo CSV":
        st . caption ( "Demo data are available only for ORCL and MSFT." )
    elif source == "Upload CSV":
        file = st . file_uploader ( "Upload OHLCV CSV" , type=["csv"] )
    training_percent = st . slider ( "Training data (%)" , 60 , 90 , 80 , 5 )

    if method in ["ARIMA" , "ARIMAX"]:
        selection = st . radio ( "ARIMA order selection" , ["AIC search" , "Manual p and q"] )
        if selection == "Manual p and q":
            p = st . number_input ( "p" , 0 , 20 , 3 )
            q = st . number_input ( "q" , 0 , 20 , 3 )
        else:
            max_order = st . number_input ( "Maximum p and q" , 0 , 10 , 2 )
            st . caption ( f"Candidates: {(max_order + 1) ** 2}. Large searches can be slow." )
    elif method == "VAR":
        max_lag = st . number_input ( "Maximum VAR lag" , 0 , 15 , 5 )
    elif method != "Linear Regression":
        iterations = st . selectbox ( "ML tuning" , [5 , 20 , 200] , format_func=lambda n: f"{n} trials" )

    run = st . button ( "Run analysis" , type="primary" , use_container_width=True )


if run:
    st . session_state . pop ( "results" , None )
    st . session_state . pop ( "details" , None )
    st . session_state . pop ( "price_chart" , None )
    st . session_state . pop ( "training_end" , None )
    try:
        if not target or ( needs_predictor and not predictor ):
            raise ValueError ( "Enter the required company ticker(s)." )
        if predictor and predictor == target:
            raise ValueError ( "The target and predictor must be different." )
        tickers = [target] + ( [predictor] if predictor else [] )
        if any ( any ( character . isspace ( ) or character in ",;" for character in ticker ) for ticker in tickers ):
            raise ValueError ( "Enter only one ticker in each individual ticker field (e.g. GOOGL)." )
        with st . spinner ( "Loading data and fitting the model..." ):
            if source == "Yahoo Finance":
                if start >= end:
                    raise ValueError ( "End date must be after start date." )
                prices = load_yahoo ( tickers , start , end )
            elif source == "Demo CSV":
                prices = load_csv ( "demo_ohlcv.csv" )
            else:
                if file is None:
                    raise ValueError ( "Please upload a CSV file first." )
                prices = load_csv ( file )
            prices = validate ( prices , tickers )
            
            price_chart = prices[[f"{ticker}_Close" for ticker in tickers]] . copy ( )
            price_chart . columns = tickers

            if is_ml:
                features_data , features = make_features ( prices , target , predictor )
                train , test = split ( features_data , training_percent )
                predicted , actual , baseline , details = run_ml (
                    train , test , features , method ,
                    iterations=iterations if method != "Linear Regression" else 5
                )
            else:
                returns = make_returns ( prices , target , predictor )
                train , test = split ( returns , training_percent )
                if method == "VAR":
                    predicted , details = run_var ( train , test , target , predictor , int ( max_lag ) )
                else:
                    manual = ( int ( p ) , int ( q ) ) if selection == "Manual p and q" else None
                    predicted , details = run_arima (
                        train , test , target , predictor , manual ,
                        int ( max_order ) if selection == "AIC search" else 2
                    )
                actual = test[target]
                baseline = float ( train[target] . mean ( ) )

            results = pd . DataFrame ( {
                "Actual (%)": actual ,
                "Prediction (%)": predicted ,
                "Zero return (%)": 0.0 ,
                "Training mean (%)": baseline
            } )
            results . index . name = "Date"
            st . session_state["results"] = results
            st . session_state["price_chart"] = price_chart
            st . session_state["training_end"] = train . index[-1]
            st . session_state["details"] = {
                **details , "Target": target , "Predictor": predictor or "Not used" ,
                "Training sessions": len ( train ) , "Testing sessions": len ( test ) ,
                "Test period": f"{test . index[0] . date()} to {test . index[-1] . date()}"
            }
    except Exception as error:
        st . error ( f"Analysis failed: {error}" )


if "results" not in st . session_state:
    st . info ( "Choose a model and click Run analysis in the sidebar." )
    st . stop ( )

results = st . session_state["results"]
details = st . session_state["details"]
actual = results["Actual (%)"] . to_numpy ( )

price_chart = st . session_state["price_chart"]

st . subheader ( "Historical stock prices" )
st . line_chart ( price_chart ,
    color = [ 'blue' , 'red' ] 
    )

st . subheader ( "Logarithmic stock prices" )
st . line_chart ( np . log ( price_chart ) ,
    color = [ 'blue' , 'red' ] 
    )

if details["Predictor"] != "Not used":
    target_ticker = details["Target"]
    predictor_ticker = details["Predictor"]

    log_returns = np . log ( price_chart ) . diff ( ) . dropna ( ) * 100
    training_returns = log_returns . loc[:st . session_state["training_end"]]

    st . subheader ( "Relationship analysis" )
    st . caption ( "Daily logarithmic returns - training data only" )

    pearson = training_returns[target_ticker] . corr ( training_returns[predictor_ticker] )

    st . write ( f"Pearson correlation: {pearson:.4f}" )

    forward = grangercausalitytests (
        training_returns[[target_ticker , predictor_ticker]] ,
        maxlag=5
    )

    backward = grangercausalitytests (
        training_returns[[predictor_ticker , target_ticker]] ,
        maxlag=5
    )

    granger_results = []

    for lag in range ( 1 , 6 ):
        granger_results . append ( {
            "Lag": lag ,
            f"{predictor_ticker} -> {target_ticker}": forward[lag][0]["ssr_ftest"][1] ,
            f"{target_ticker} -> {predictor_ticker}": backward[lag][0]["ssr_ftest"][1]
        } )

    st . write ( "Granger causality test (p-values)" )
    st . dataframe (
        pd . DataFrame ( granger_results ) . round ( 4 ) ,
        hide_index=True
    )

    st . caption ( "A p-value below 0.05 indicates statistical evidence at that lag. Granger causality does not imply actual causation." )

log_returns = np . log ( price_chart ) . diff ( ) * 100
log_returns = log_returns . dropna ( )

st . subheader ( "Daily logarithmic returns (%)" )
st . line_chart (
    log_returns ,
    color = [ "#0066CC" , "#87CEEB" ]
)

st . subheader ( "Forecast evaluation" )
st . caption ( f"Last completed run: {details['Model']} | {details['Target']} | {details['Test period']}" )
rows = []
for name , column in [
    ( details["Model"] , "Prediction (%)" ) ,
    ( "Zero-return benchmark" , "Zero return (%)" ) ,
    ( "Training-mean benchmark" , "Training mean (%)" )
]:
    estimate = results[column] . to_numpy ( )
    rows . append ( {
        "Model": name ,
        "RMSE (percentage points)": float ( np . sqrt ( np . mean ( ( actual - estimate ) ** 2 ) ) ) ,
        "MAE (percentage points)": float ( np . mean ( np . abs ( actual - estimate ) ) )
    } )
st . dataframe ( pd . DataFrame ( rows ) , hide_index=True , use_container_width=True )

st . subheader ( "Actual versus predicted returns" )
st . line_chart ( 
    results[["Actual (%)" , "Prediction (%)"]] ,
    color = [ 'blue' , 'red' ] 
    )

with st . expander ( "Model details" ):
    st . json ( details )
with st . expander ( "Forecast data" ):
    st . dataframe ( results , use_container_width=True )
st . download_button (
    "Download forecasts (CSV)" ,
    data=results . to_csv ( ) . encode ( "utf-8" ) ,
    file_name="jmforecasting_forecasts.csv" , mime="text/csv"
)
st . caption ( "Historical one-step-ahead evaluation. Not a trading recommendation." )
