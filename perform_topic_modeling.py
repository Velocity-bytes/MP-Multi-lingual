import pandas as pd
from bertopic import BERTopic
import numpy as np
from pathlib import Path
import argparse

# Paths
BASE_DIR = Path(__file__).parent
INPUT_PATH = BASE_DIR / "data" / "processed" / "news_multilingual_with_embeddings.parquet"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "news_with_topics.parquet"
TOPIC_INFO_PATH = BASE_DIR / "reports" / "topic_info.csv"
FIGURE_PATH = BASE_DIR / "reports" / "figures" / "topics_barchart.html"

def perform_topic_modeling(args):
    print(f"Loading data from {INPUT_PATH}...")
    try:
        df = pd.read_parquet(INPUT_PATH)
        print(f"Loaded {len(df)} rows.")

        if "embedding" not in df.columns:
            print("Error: 'embedding' column not found.")
            return

        # Sampling
        if args.sample and len(df) > args.sample:
            print(f"Sampling {args.sample} rows...")
            df = df.sample(args.sample, random_state=42).reset_index(drop=True)

        # Prepare embeddings
        print("Preparing embeddings...")
        # Convert list of floats to numpy array
        # Parquet stores lists, need to stack them
        embeddings = np.stack(df["embedding"].values)
        print(f"Embeddings shape: {embeddings.shape}")
        
        # Prepare text
        docs = df["text_clean"].astype(str).tolist()

        # Initialize BERTopic
        # calculate_probabilities=False prevents massive memory usage
        # verbose=True shows progress
        print("Initializing BERTopic...")
        topic_model = BERTopic(verbose=True, calculate_probabilities=False)

        # Fit and Transform
        # Note: We pass embeddings=embeddings to skip recalculation
        print("Fitting model (this might take a few minutes)...")
        topics, probs = topic_model.fit_transform(docs, embeddings=embeddings)

        # Assign topics to DataFrame
        df["topic"] = topics
        
        # Get topic info (name/keywords)
        topic_info = topic_model.get_topic_info()
        
        # Save results FIRST to avoid losing work due to print errors
        print(f"Saving labeled data to {OUTPUT_PATH}...")
        df.to_parquet(OUTPUT_PATH, index=False)
        
        # Map topic names to dataframe
        # get_topic_info returns DataFrame with 'Topic', 'Name', etc.
        # We merge or map. BERTopic has get_document_info but manual map is faster for just names.
        topic_name_map = dict(zip(topic_info["Topic"], topic_info["Name"]))
        df["topic_name"] = df["topic"].map(topic_name_map)
        
        # Save refined if needed, but above parquet has 'topic' col. 
        # Ideally we want topic_name too. Resaving.
        df.to_parquet(OUTPUT_PATH, index=False)

        print("\nTop 10 Topics (Check reports/topic_info.csv for details):")
        try:
            print(topic_info.head(10))
        except Exception:
            print("Could not print topics to console due to encoding issues.")
        
        # Save reports
        Path(TOPIC_INFO_PATH).parent.mkdir(parents=True, exist_ok=True)
        print(f"Saving topic info to {TOPIC_INFO_PATH}...")
        topic_info.to_csv(TOPIC_INFO_PATH, index=False)
        
        # Visualize
        Path(FIGURE_PATH).parent.mkdir(parents=True, exist_ok=True)
        print(f"Saving visualization to {FIGURE_PATH}...")
        fig = topic_model.visualize_barchart(top_n_topics=10)
        fig.write_html(FIGURE_PATH)
        
        print("Done!")

    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None, help="Number of rows to sample")
    args = parser.parse_args()
    
    perform_topic_modeling(args)
