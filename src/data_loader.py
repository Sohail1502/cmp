import requests
import yfinance as yf
import pandas as pd
import os

class DataLoader:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)

    def fetch_data(self, ticker, start_date='2018-01-01', end_date=None, interval='1d'):
        """
        Fetches historical data from Yahoo Finance.
        Caches data to CSV to prevent rate limiting and for offline use.
        """
        file_path = os.path.join(self.data_dir, f"{ticker}_{interval}.csv")
        
        # Simple caching logic: if file exists and is recent (simulated by just checking existence for now), read it.
        # For production, we'd check timestamp or force_update flag.
        if os.path.exists(file_path):
            print(f"Loading {ticker} data from cache...")
            df = pd.read_csv(file_path, parse_dates=['Date'], index_col='Date')
            return df

        print(f"Downloading {ticker} data from Yahoo Finance...")
        df = yf.download(ticker, start=start_date, end=end_date, interval=interval, progress=False)
        
        # Flatten MultiIndex columns if present (common in recent yfinance versions)
        if isinstance(df.columns, pd.MultiIndex):
            # If the level 1 is the ticker (e.g. 'BTC-USD'), we just want level 0 (e.g. 'Close')
            df.columns = df.columns.get_level_values(0)
        
        if df.empty:
            raise ValueError(f"No data found for {ticker}")

        # Ensure index is datetime
        df.index = pd.to_datetime(df.index)
        
        df.to_csv(file_path)
        print(f"Data saved to {file_path}")
        
        return df

    def get_current_price(self, ticker):
        """
        Fetches the latest available price for the ticker.
        """
        # We use a short period to get the latest data
        df = yf.download(ticker, period='1d', interval='1m', progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        if not df.empty:
            return df['Close'].iloc[-1]
        else:
             # Fallback to daily if 1m not available
            df = yf.download(ticker, period='5d', interval='1d', progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if not df.empty:
                return df['Close'].iloc[-1]
        return None


    def fetch_fear_and_greed(self, limit=365):
        """
        Fetches Fear and Greed Index data from https://api.alternative.me/fng/
        Returns a DataFrame with 'fng_value' and 'fng_classification'.
        """
        url = f"https://api.alternative.me/fng/?limit={limit}&format=json"
        try:
            print("Fetching Fear and Greed Index...")
            r = requests.get(url)
            data = r.json()
            if data['metadata']['error']:
                print(f"Error fetching F&G: {data['metadata']['error']}")
                return None
            
            df = pd.DataFrame(data['data'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
            df.set_index('timestamp', inplace=True)
            df.index.name = 'Date'
            
            # Keep relevant columns and ensure numeric
            df = df[['value', 'value_classification']]
            df.rename(columns={'value': 'fng_value', 'value_classification': 'fng_class'}, inplace=True)
            df['fng_value'] = pd.to_numeric(df['fng_value'])
            
            # Sort index (API returns newest first)
            df.sort_index(inplace=True)
            return df
        except Exception as e:
            print(f"Failed to fetch Fear & Greed Index: {e}")
            return None



    def calculate_current_altseason_index(self):
        """
        Simulates Altcoin Season Index.
        Metric: % of Top 10 Altcoins that outperformed BTC in the last 90 days.
        """
        top_alts = ['ETH-USD', 'BNB-USD', 'SOL-USD', 'XRP-USD', 'ADA-USD', 
                    'AVAX-USD', 'DOGE-USD', 'DOT-USD', 'TRX-USD', 'LINK-USD']
        
        print("Calculating Simulated Altcoin Season Index (may take a moment to fetch 90d data)...")
        
        try:
            # Get BTC 90d performance
            btc_df = yf.download('BTC-USD', period='95d', interval='1d', progress=False)
            if isinstance(btc_df.columns, pd.MultiIndex): btc_df.columns = btc_df.columns.get_level_values(0)
            
            if btc_df.empty or len(btc_df) < 90:
                print("Not enough BTC data for index.")
                return None
                
            btc_90d_perf = (btc_df['Close'].iloc[-1] - btc_df['Close'].iloc[-90]) / btc_df['Close'].iloc[-90]
            
            outperform_count = 0
            valid_alts = 0
            
            for alt in top_alts:
                try:
                    df = yf.download(alt, period='95d', interval='1d', progress=False)
                    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
                    
                    if not df.empty and len(df) >= 90:
                        perf = (df['Close'].iloc[-1] - df['Close'].iloc[-90]) / df['Close'].iloc[-90]
                        if perf > btc_90d_perf:
                            outperform_count += 1
                        valid_alts += 1
                except Exception as e:
                    pass
            
            if valid_alts == 0:
                return 0
                
            index_value = (outperform_count / valid_alts) * 100
            return int(index_value)
            
        except Exception as e:
            print(f"Error calculating Altseason Index: {e}")
            return None

if __name__ == "__main__":
    # Test
    loader = DataLoader()
    df = loader.fetch_data('BTC-USD')
    print(df.head())
