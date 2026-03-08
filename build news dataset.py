import pandas as pd
from pathlib import Path

# ======================================================
# Base paths (SAFE)
# ======================================================
BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ======================================================
# Helper
# ======================================================
def standardize_columns(df, text_col, date_col):
    df = df.copy()
    df["text"] = df[text_col].astype(str)
    df["timestamp"] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True, format="mixed")
    return df[["text", "timestamp"]]


# ======================================================
# 1. ENGLISH NEWS (CORRECT PATH)
# ======================================================
def load_english_news():
    dfs = []

    files = {
        "reuters_headlines.csv": ("Headlines", "Time"),
        "cnbc_headlines.csv": ("Headlines", "Time"),
        "guardian_headlines.csv": ("Headlines", "Time"),
    }

    for file, (text_col, date_col) in files.items():
        path = RAW_DIR / "english" / file

        if not path.exists():
            print(f"⚠️ Warning: Missing file {path}")
            continue

        df = pd.read_csv(path)
        df = standardize_columns(df, text_col, date_col)
        df["source"] = file.replace("_headlines.csv", "")
        dfs.append(df)

    if not dfs:
        return pd.DataFrame(columns=["text", "timestamp", "source"])
        
    return pd.concat(dfs, ignore_index=True)


# ======================================================
# 2. MARATHI NEWS (train + valid)
# ======================================================
def load_marathi_news():
    dfs = []

    for file in ["train.csv", "valid.csv"]:
        path = RAW_DIR / "marathi" / file

        if not path.exists():
            print(f"⚠️ Warning: Missing file {path}")
            continue

        df = pd.read_csv(path, encoding="utf-8")
        
        # Marathi dataset might lack a date column
        # We will keep the text and set timestamp to NaT
        renamed_cols = {}
        if "headline" in df.columns:
            renamed_cols["headline"] = "text"
        
        df = df.rename(columns=renamed_cols)
        
        if "text" not in df.columns:
            print(f"⚠️ Warning: 'headline' column missing in {file}")
            continue
            
        df["timestamp"] = pd.NaT  # No date available
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        
        df = df[["text", "timestamp"]]
        df["source"] = "marathi_news"
        dfs.append(df)

    if not dfs:
        return pd.DataFrame(columns=["text", "timestamp", "source"])

    df_final = pd.concat(dfs, ignore_index=True)
    print(f"Loaded Marathi news: {len(df_final)} rows")
    return df_final


# ======================================================
# 3. HINDI NEWS
# ======================================================
def load_hindi_news():
    path = RAW_DIR / "hindi" / "hindi_news_dataset.csv"

    if not path.exists():
        print(f"⚠️ Warning: Missing file {path}")
        return pd.DataFrame(columns=["text", "timestamp", "source"])

    df = pd.read_csv(path)
    # Hindi dataset has Capitalized columns: Headline, Date
    df = standardize_columns(df, "Headline", "Date")
    df["source"] = "hindi_news"
    return df


# ======================================================
# 4. TELUGU NEWS
# ======================================================
def load_telugu_news():
    # Updated filename based on actual directory listing
    path = RAW_DIR / "telugu" / "telugu_news_dataset (1).parquet"
    
    # Fallback to original name if (1) doesn't exist
    if not path.exists():
        path = RAW_DIR / "telugu" / "telugu_news_dataset.parquet"

    if not path.exists():
        print(f"⚠️ Warning: Missing file {path}")
        return pd.DataFrame(columns=["text", "timestamp", "source"])

    df = pd.read_parquet(path)
    
    # Telugu data has 'text' column but no date column.
    # It has 'title', 'text', 'category'.
    
    # Create timestamp column
    df["timestamp"] = pd.NaT
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    
    # Ensure text column is present (it is named 'text' in the parquet file)
    if "text" not in df.columns and "headline" in df.columns:
        df = df.rename(columns={"headline": "text"})

    if "text" not in df.columns:
        print("⚠️ Warning: 'text' column missing in Telugu dataset")
        return pd.DataFrame(columns=["text", "timestamp", "source"])

    # Select only relevant columns
    df = df[["text", "timestamp"]]
        
    df["source"] = "telugu_news"
    print(f"Loaded Telugu news: {len(df)} rows")
    return df


# ======================================================
# BUILD DATASET
# ======================================================
def build_unified_news_dataset():
    print("Loading English news...")
    df_en = load_english_news()

    print("Loading Marathi news...")
    df_mr = load_marathi_news()

    print("Loading Hindi news...")
    df_hi = load_hindi_news()

    print("Loading Telugu news...")
    df_te = load_telugu_news()

    print("Combining datasets...")
    news_df = pd.concat([df_en, df_mr, df_hi, df_te], ignore_index=True)

    # Drop only if text is missing. Keep rows with NaT timestamp.
    news_df.dropna(subset=["text"], inplace=True)
    news_df = news_df[news_df["text"].str.len() >= 5]

    news_df["date"] = news_df["timestamp"].dt.date
    news_df.drop_duplicates(subset=["text", "date"], inplace=True)
    news_df.sort_values("timestamp", inplace=True)

    output_path = PROCESSED_DIR / "news_multilingual_clean.csv"
    news_df.to_csv(output_path, index=False)
    print(f"Saved cleaned dataset to:\n{output_path}")

    print(f"Total rows: {len(news_df)}")
    print("Final size:", len(news_df))


# ======================================================
# RUN
# ======================================================
if __name__ == "__main__":
    build_unified_news_dataset()
