import yfinance as yf
import pandas as pd
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
OUTPUT_PATH = BASE_DIR / "data" / "raw" / "market_data.csv"

def fetch_market_data():
    print("Fetching NIFTY 50 data...")
    # NIFTY 50 symbol on Yahoo Finance is ^NSEI
    ticker = "^NSEI"
    
    # Date range should cover the news dataset
    # Our news is from 2017-12-17 to 2023-09-29 approximately
    start_date = "2017-01-01"
    end_date = "2024-01-01"
    
    try:
        data = yf.download(ticker, start=start_date, end=end_date)
        
        if data.empty:
            print("No data found. Check your internet connection or ticker symbol.")
            return

        print(f"Downloaded {len(data)} rows.")
        
        # Reset index to get Date column
        data = data.reset_index()
        
        # Ensure Date is datetime
        data['Date'] = pd.to_datetime(data['Date'])
        
        # Save
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Saving to {OUTPUT_PATH}...")
        data.to_csv(OUTPUT_PATH, index=False)
        print("Done.")
        
    except Exception as e:
        print(f"Error fetching data: {e}")

if __name__ == "__main__":
    fetch_market_data()
