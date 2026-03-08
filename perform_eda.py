import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
DATA_PATH = r"c:\Users\hp\Documents\College\Sem 6\Natural Language Processing\Project New\data\processed\news_multilingual_clean.csv"
FIGURES_DIR = BASE_DIR / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

def perform_eda():
    print(f"Loading data from {DATA_PATH}...")
    try:
        df = pd.read_csv(DATA_PATH)
        
        # Convert timestamp to datetime
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        
        # 1. Source Distribution
        plt.figure(figsize=(10, 6))
        sns.countplot(data=df, y="source", order=df['source'].value_counts().index)
        plt.title("Article Count by Source")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "articles_per_source.png")
        print(f"Saved source distribution to {FIGURES_DIR / 'articles_per_source.png'}")
        
        # 2. Temporal Distribution (Grouping by Month)
        # Drop NaT for temporal plot
        df_time = df.dropna(subset=["timestamp"]).copy()
        df_time["month_year"] = df_time["timestamp"].dt.to_period("M")
        
        plt.figure(figsize=(12, 6))
        # Count articles per month per source
        temporal_counts = df_time.groupby(["month_year", "source"]).size().unstack(fill_value=0)
        temporal_counts.plot(kind="area", stacked=True, figsize=(12, 6), alpha=0.7)
        plt.title("Articles over Time by Source")
        plt.ylabel("Number of Articles")
        plt.xlabel("Date")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "temporal_distribution.png")
        print(f"Saved temporal distribution to {FIGURES_DIR / 'temporal_distribution.png'}")
        
        # 3. Text Length Distribution
        df["text_length"] = df["text"].str.len()
        plt.figure(figsize=(10, 6))
        sns.histplot(data=df, x="text_length", hue="source", bins=50, log_scale=(True, False), element="step")
        plt.title("Text Length Distribution (Log Scale X)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "text_length_distribution.png")
        print(f"Saved text length distribution to {FIGURES_DIR / 'text_length_distribution.png'}")

        # Summary Stats
        print("\n--- Summary Statistics ---")
        print(f"Total Rows: {len(df)}")
        print(f"Date Range: {df_time['timestamp'].min()} to {df_time['timestamp'].max()}")
        print("\nSource Counts:")
        print(df["source"].value_counts())
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    perform_eda()
