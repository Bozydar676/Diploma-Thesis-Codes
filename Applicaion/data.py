from datetime import timedelta
import numpy as np
import pandas as pd

FIELDS = ["Open", "High", "Low", "Close", "Volume"]

def load_yahoo ( tickers , start , end ):
    import yfinance as yf

    tables = []
    for ticker in tickers:
        history = yf . download (
            ticker , start=str ( start ) , end=str ( end + timedelta ( days=1 ) ) ,
            auto_adjust=False , progress=False , threads=False
        )
        if isinstance ( history . columns , pd . MultiIndex ):
            history . columns = history . columns . get_level_values ( 0 )
        if history . empty:
            raise ValueError ( f"No data was returned for {ticker}." )
        table = history[FIELDS] . copy ( )
        table . columns = [f"{ticker}_{field}" for field in FIELDS]
        tables . append ( table )
    return pd . concat ( tables , axis=1 , join="inner" ) . dropna ( )


def load_csv ( file ):
    data = pd . read_csv ( file , parse_dates=["Date"] )
    return data . set_index ( "Date" ) . sort_index ( )


def validate ( data , tickers ):
    if not isinstance ( data . index , pd . DatetimeIndex ):
        raise ValueError ( "The data must have a Date column." )
    needed = [f"{ticker}_{field}" for ticker in tickers for field in FIELDS]
    missing = [field for field in needed if field not in data . columns]
    if missing:
        raise ValueError ( "Missing columns: " + ", ".join ( missing ) )
    data = data[needed] . apply ( pd . to_numeric , errors="coerce" )
    data = data . replace ( [np . inf , -np . inf] , np . nan )
    # Invalid or zero-volume sessions cannot be used for OHLCV indicators.
    data = data . where ( data > 0 ) . dropna ( )
    data = data[~data . index . duplicated ( keep="last" )] . sort_index ( )
    if len ( data ) < 150:
        raise ValueError ( "At least 150 complete trading sessions are required." )
    return data


def split ( data , training_percent ):
    cut = int ( len ( data ) * training_percent / 100 )
    if cut < 100 or len ( data ) - cut < 15:
        raise ValueError ( "The data must contain at least 100 training and 15 test sessions." )
    return data . iloc[:cut] , data . iloc[cut:]
