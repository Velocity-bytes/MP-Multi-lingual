import pandas as pd
from pathlib import Path

path = Path(r"c:\Users\hp\Documents\College\Sem 6\Natural Language Processing\Project New\data\raw\telugu\telugu_news_dataset (1).parquet")
try:
    df = pd.read_parquet(path)
    print("Columns:", df.columns.tolist())
    print("First row:", df.iloc[0].to_dict())
except Exception as e:
    print(f"Error: {e}")
