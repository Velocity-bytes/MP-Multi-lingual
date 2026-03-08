import pandas as pd
from pathlib import Path

marathi_path = Path(r"c:\Users\hp\Documents\College\Sem 6\Natural Language Processing\Project New\data\raw\marathi\train.csv")
telugu_path = Path(r"c:\Users\hp\Documents\College\Sem 6\Natural Language Processing\Project New\data\raw\telugu\telugu_news_dataset (1).parquet")

print("--- Marathi Columns ---")
if marathi_path.exists():
    try:
        df = pd.read_csv(marathi_path, nrows=0)
        print(df.columns.tolist())
    except Exception as e:
        print(f"Error reading Marathi: {e}")
else:
    print("Marathi file not found")

print("\n--- Telugu Columns ---")
if telugu_path.exists():
    try:
        df = pd.read_parquet(telugu_path)
        print(df.columns.tolist())
    except Exception as e:
        print(f"Error reading Telugu: {e}")
else:
    print("Telugu file not found")
