import pandas as pd
import re
import unicodedata
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
INPUT_PATH = r"c:\Users\hp\Documents\College\Sem 6\Natural Language Processing\Project New\data\processed\news_multilingual_clean.csv"
OUTPUT_PATH = r"c:\Users\hp\Documents\College\Sem 6\Natural Language Processing\Project New\data\processed\news_multilingual_preprocessed.csv"

# Language Mapping
SOURCE_TO_LANG = {
    "reuters": "en",
    "guardian": "en",
    "cnbc": "en",
    "hindi_news": "hi",
    "marathi_news": "mr",
    "telugu_news": "te"
}

def clean_text(text):
    if not isinstance(text, str):
        return ""
    
    # 1. Normalize Unicode (NFKC)
    text = unicodedata.normalize("NFKC", text)
    
    # 2. Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)
    
    # 3. Remove HTML tags
    text = re.sub(r"<.*?>", "", text)
    
    # 4. Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    
    return text

def preprocess_dataset():
    print(f"Loading data from {INPUT_PATH}...")
    try:
        df = pd.read_csv(INPUT_PATH)
        
        # 1. Assign Language Codes
        print("Assigning language codes...")
        df["language"] = df["source"].map(SOURCE_TO_LANG)
        
        # Verify mapping
        if df["language"].isnull().any():
            print("⚠️ Warning: Some sources could not be mapped to a language!")
            print(df[df["language"].isnull()]["source"].unique())
        
        # 2. Clean Text
        print("Cleaning text (removing URLs, HTML, normalizing)...")
        # Use simple apply for clarity; could be vectorized if too slow, but sufficient for 250k rows
        df["text_clean"] = df["text"].apply(clean_text)
        
        # 3. Filter empty after cleaning
        initial_len = len(df)
        df = df[df["text_clean"].str.len() > 0]
        print(f"Dropped {initial_len - len(df)} rows with empty clean text.")
        
        # 4. Save
        df.to_csv(OUTPUT_PATH, index=False)
        print(f"Saved preprocessed dataset to:\n{OUTPUT_PATH}")
        print(f"Total rows: {len(df)}")
        print("\nLanguage Distribution:")
        print(df["language"].value_counts())
        
        # Sample check
        print("\nSample Cleaned Text:")
        print(df[["text", "text_clean", "language"]].head())

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    preprocess_dataset()
