import pandas as pd
import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import TimeSeriesSplit
import matplotlib.pyplot as plt

# Paths
BASE_DIR = Path(__file__).parent
SENTIMENT_PATH = BASE_DIR / "data" / "processed" / "news_daily_sentiment.csv"
INPUT_DATA_PATH = BASE_DIR / "data" / "processed" / "news_with_latent_sentiment.csv"
MARKET_PATH = BASE_DIR / "data" / "raw" / "market_data.csv"
OUTPUT_PATH = BASE_DIR / "models" / "lstm_market_model.pth"
PLOT_PATH = BASE_DIR / "reports" / "figures" / "market_sentiment_predictions.png"

class MarketLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim=1, num_layers=1):
        super(MarketLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :]) # Take last time step
        return out

def aggregate_sentiment():
    print(f"Loading component sentiment from {INPUT_DATA_PATH}...")
    if not INPUT_DATA_PATH.exists():
        print("Latent sentiment data missing. Please run the previous steps first.")
        return False
        
    df = pd.read_csv(INPUT_DATA_PATH)
    
    # Needs a date column to merge with market data
    if 'date' in df.columns:
        df['Date'] = pd.to_datetime(df['date']).dt.date
    elif 'timestamp' in df.columns:
        df['Date'] = pd.to_datetime(df['timestamp']).dt.date
    else:
        print("No date column found.")
        return False

    # Aggregate by date
    if 'latent_sentiment' in df.columns:
        sent_col = 'latent_sentiment'
    elif 'vader_score' in df.columns:
        sent_col = 'vader_score'
    else:
        print("No sentiment column found.")
        return False

    daily_sentiment = df.groupby('Date')[sent_col].mean().reset_index()
    daily_sentiment.columns = ['Date', 'daily_sentiment']
    
    daily_sentiment.to_csv(SENTIMENT_PATH, index=False)
    print(f"Aggregated daily sentiment saved to {SENTIMENT_PATH}")
    return True

def prepare_data(lookback=5):
    if not SENTIMENT_PATH.exists():
        success = aggregate_sentiment()
        if not success:
            return None, None, None, None, None

    print("Loading data...")
    sentiment_df = pd.read_csv(SENTIMENT_PATH)
    sentiment_df['Date'] = pd.to_datetime(sentiment_df['Date'])
    
    if not MARKET_PATH.exists():
        print("Market data missing. Run fetch_market_data.py first.")
        return None, None, None, None, None
        
    market_df = pd.read_csv(MARKET_PATH, skiprows=[1])
    market_df['Date'] = pd.to_datetime(market_df['Date'])
    
    # Calculate market return 
    # Percentage change of Adjusted Close (if available) or Close
    close_col = 'Adj Close' if 'Adj Close' in market_df.columns else 'Close'
    market_df['Return'] = market_df[close_col].pct_change()
    
    # Merge datasets
    merged_df = pd.merge(market_df, sentiment_df, on='Date', how='inner')
    merged_df = merged_df.dropna(subset=['Return', 'daily_sentiment'])
    merged_df = merged_df.sort_values('Date')
    
    if len(merged_df) < lookback + 1:
        print(f"Not enough data after merging. Only {len(merged_df)} rows found.")
        return None, None, None, None, None

    print(f"Merged dataset has {len(merged_df)} days of data.")
    
    # Prepare features and target
    # Feature 1: Past daily_sentiment
    # Feature 2: Past Return
    # Target: Next day's Return
    
    features = merged_df[['daily_sentiment', 'Return']].values
    targets = merged_df['Return'].values[lookback:] # Shifted by 'lookback' steps
    date_index = merged_df['Date'].values[lookback:] # Corresponding dates
    
    # Scale features
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)
    
    X, y = [], []
    for i in range(len(features_scaled) - lookback):
        X.append(features_scaled[i:i+lookback])
        y.append(targets[i])
        
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32).reshape(-1, 1)
    
    return X, y, scaler, date_index, targets

def train_lstm():
    lookback = 5
    X, y, scaler, date_index, original_targets = prepare_data(lookback)
    
    if X is None or len(X) == 0:
        print("Data preparation failed or returned empty arrays.")
        return
        
    print(f"Prepared sequences. X shape: {X.shape}, y shape: {y.shape}")

    # Train/Test Split (Temporal, 80% train, 20% test)
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    dates_test = date_index[:split_idx], date_index[split_idx:]
    
    X_train_tensor = torch.tensor(X_train)
    y_train_tensor = torch.tensor(y_train)
    X_test_tensor = torch.tensor(X_test)
    y_test_tensor = torch.tensor(y_test)
    
    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training LSTM on {device}...")
    
    model = MarketLSTM(input_dim=2, hidden_dim=32, num_layers=2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    criterion = nn.MSELoss()
    
    epochs = 50
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_X, batch_y in loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            out = model(batch_X)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        if (epoch+1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_out = model(X_test_tensor.to(device))
                val_loss = criterion(val_out, y_test_tensor.to(device)).item()
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {total_loss/len(loader):.6f} | Test Loss: {val_loss:.6f}")
            
    # Save Model
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), OUTPUT_PATH)
    print(f"Saved model to {OUTPUT_PATH}")
    
    # Basic Evaluation & Plotting
    model.eval()
    with torch.no_grad():
        predictions = model(X_test_tensor.to(device)).cpu().numpy()
    
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 6))
    plt.plot(pd.to_datetime(dates_test[1]), y_test, label='Actual Return', alpha=0.7)
    plt.plot(pd.to_datetime(dates_test[1]), predictions, label='Predicted Return', color='red', alpha=0.7)
    plt.title('Market Sentiment Impact Prediction (Hold-out Test)')
    plt.xlabel('Date')
    plt.ylabel('Return')
    plt.legend()
    plt.grid(True)
    plt.savefig(PLOT_PATH)
    print(f"Saved prediction plot to {PLOT_PATH}")
    print("Done Pipeline Step 8.")

if __name__ == "__main__":
    train_lstm()
