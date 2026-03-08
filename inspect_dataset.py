import pandas as pd
from pathlib import Path

# Path to the processed file
file_path = Path(r"c:\Users\hp\Documents\College\Sem 6\Natural Language Processing\Project New\data\processed\news_multilingual_clean.csv")

if not file_path.exists():
    print(f"File not found: {file_path}")
else:
    try:
        df = pd.read_csv(file_path)
        print("Dataset loaded successfully.")
        print(f"Total rows: {len(df)}")
        print("\nSource distribution:")
        print(df["source"].value_counts(dropna=False))
        
        # Check for nulls in critical columns
        print("\nNull values:")
        print(df.isnull().sum())
        
        print("\nMissing timestamps by source:")
        print(df[df["timestamp"].isnull()]["source"].value_counts())
        
    except Exception as e:
        print(f"Error reading file: {e}")
