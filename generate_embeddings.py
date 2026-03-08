import pandas as pd
from sentence_transformers import SentenceTransformer
import torch
from pathlib import Path
import numpy as np

# Paths
BASE_DIR = Path(__file__).parent
INPUT_PATH = r"c:\Users\hp\Documents\College\Sem 6\Natural Language Processing\Project New\data\processed\news_multilingual_preprocessed.csv"
OUTPUT_PATH = r"c:\Users\hp\Documents\College\Sem 6\Natural Language Processing\Project New\data\processed\news_multilingual_with_embeddings.parquet"

# Model
MODEL_NAME = 'paraphrase-xlm-r-multilingual-v1'

def generate_embeddings():
    print(f"Loading data from {INPUT_PATH}...")
    try:
        # Load only necessary columns to save memory if needed
        df = pd.read_csv(INPUT_PATH)
        print(f"Loaded {len(df)} rows.")

        # Check for GPU
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")

        # Load Model
        print(f"Loading model: {MODEL_NAME}...")
        model = SentenceTransformer(MODEL_NAME, device=device)

        # Generate Embeddings
        print("Generating embeddings (this may take a while)...")
        # Ensure text is string and not empty
        texts = df["text_clean"].astype(str).tolist()
        
        # Encode
        embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)
        
        # Convert to list of lists for Parquet storage (or numpy array)
        # Parquet handles lists correctly.
        df["embedding"] = list(embeddings)

        # Save as Parquet
        print(f"Saving to {OUTPUT_PATH}...")
        df.to_parquet(OUTPUT_PATH, index=False)
        print("Done!")
        
        # Verification
        print("\nVerification:")
        print(f"Output shape: {df.shape}")
        print(f"Embedding shape: {len(df['embedding'].iloc[0])} dimensions")
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    generate_embeddings()
