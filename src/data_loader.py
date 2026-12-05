import yfinance as yf
import pandas as pd

def fetch_market_data(ticker: str, period: str = "2y") -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval="1d", progress=False)
    if df.empty:
        raise ValueError(f"No data returned for ticker: {ticker}")
    
    # Flatten multi-index columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
        
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if len(df) < 30:
        raise ValueError(f"Insufficient historical rows ({len(df)}) for {ticker}")
        
    return df
