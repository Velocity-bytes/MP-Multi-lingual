import pandas as pd
import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib

# Paths
BASE_DIR = Path(__file__).parent
INPUT_PATH = BASE_DIR / "data" / "processed" / "news_with_weak_sentiment.parquet"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "news_with_latent_sentiment.csv"
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.pth"

# Simple MLP for Sentiment Refining
class SentimentRefiner(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=64):
        super(SentimentRefiner, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
            nn.Tanh() # Output -1 to 1
        )
        
    def forward(self, x):
        return self.net(x)

def train_sentiment_model():
    print(f"Loading data from {INPUT_PATH}...")
    if not INPUT_PATH.exists():
        print("Input file not found. Run generate_sentiment_labels.py first.")
        return

    df = pd.read_parquet(INPUT_PATH)
    
    # Check if we have embeddings and weak labels
    if "embedding" not in df.columns:
        print("Error: Embeddings not found.")
        return
        
    # Prepare Inputs
    print("Preparing data...")
    X = np.array(df["embedding"].tolist())
    
    # Prepare Targets (Weak Supervision Aggregation)
    # We combine VADER and FinBERT. 
    # If FinBERT is NaN (non-English), we might rely on VADER or imputation.
    # Simple strategy: Average available scores.
    
    def aggregate_weak_labels(row):
        scores = []
        if pd.notnull(row.get('vader_score')):
            scores.append(row['vader_score'])
        if pd.notnull(row.get('finbert_score')):
            scores.append(row['finbert_score'])
            
        if not scores:
            return 0.0
        return np.mean(scores)
        
    y = df.apply(aggregate_weak_labels, axis=1).values.astype(np.float32)
    
    # Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Convert to Tensors
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)
    
    # Train
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {device}...")
    
    model = SentimentRefiner().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    batch_size = 64
    epochs = 5
    
    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_X, batch_y in loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        # Validation
        model.eval()
        with torch.no_grad():
            val_out = model(X_val_tensor.to(device))
            val_loss = criterion(val_out, y_val_tensor.to(device)).item()
            
        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(loader):.4f} | Val Loss: {val_loss:.4f}")
        
    # Generate Latent Sentiment for all data
    print("Generating latent sentiment scores...")
    model.eval()
    all_X = torch.tensor(X, dtype=torch.float32).to(device)
    with torch.no_grad():
        latent_scores = model(all_X).cpu().numpy().flatten()
        
    df['latent_sentiment'] = latent_scores
    
    # Save Refined Data (CSV for lighter usage or Parquet)
    # The user wants "Aggregate sentiment at a daily level" - we can do that here or in next step.
    # We'll save the full dataset with latent scores.
    # We drop embeddings to save space if needed, but user might want them?
    # User said "Stage-wise... each stage produces interpretable output".
    
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving to {OUTPUT_PATH}...")
    
    # Drop embedding column for CSV export to save space, keeping Parquet for full data
    cols_to_save = [c for c in df.columns if c != 'embedding']
    df[cols_to_save].to_csv(OUTPUT_PATH, index=False)
    
    # Also save model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print("Done.")

if __name__ == "__main__":
    train_sentiment_model()
