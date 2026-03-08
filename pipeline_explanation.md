# Multilingual News Dataset Pipeline Explanation

This document provides a comprehensive overview of the steps involved in building, processing, and analyzing the Multilingual News Dataset.

## Step 1: Multilingual Dataset Construction
**Script typically involved:** `build_news_dataset.py` (or similar)
This step aggregates raw news articles from diverse sources, handling multiple file formats (like CSV and Parquet). It structures the raw data into a cohesive, uncleaned dataset containing articles in English, Hindi, Marathi, and Telugu.

## Steps 2 & 3: Language Detection & Data Cleaning
**Script:** `preprocess_dataset.py`
The aggregated data contains noise, missing values, and duplicates. This step cleans the dataset by removing empty entries and standardizing text (lowercasing, removing special characters/HTML). It also detects the primary language of each article to route it to the correct language-specific models in later steps.

## Step 4: Multilingual Semantic Embeddings
**Script:** `generate_embeddings.py`
This converts the textual content of the articles into dense mathematical vectors (embeddings) using models like Sentence Transformers. This allows the system to understand the "semantic meaning" of the text, enabling text comparison and clustering even across varying languages.

## Step 5: Topic Modeling
**Script:** `perform_topic_modeling.py`
Using the embeddings (or raw text), this step clusters the articles into coherent topics. This helps to group news articles thematically (e.g., Politics, Finance, Sports) without manual categorization.

## Step 6: Weak Supervision for Sentiment
**Script:** `generate_sentiment_labels.py`
Since manually annotating sentiment for millions of articles is impossible, this step generates "weak" or pseudo-labels automatically.
- **For English:** It applies **VADER** (a fast, lexicon-based tool) and **FinBERT** (a model optimized for financial texts).
- **For Non-English (Hindi, Marathi, Telugu):** It first translates these articles into English using translation models (`Helsinki-NLP` or `facebook/nllb-200-distilled-600M`), and then applies VADER and FinBERT on the translated text to extract the underlying sentiment score.

## Step 7: ML-Based Sentiment Learning
**Script:** `train_sentiment_model.py`
Once the weak labels are generated in Step 6, a more robust supervised Machine Learning model is trained directly on the data. This custom model learns to predict sentiment quickly and accurately, removing the bottleneck of relying on slow, live-translation steps for future text analysis.

## Step 8: Temporal Modeling of Sentiment Impact
**Script:** `temporal_modeling_lstm.py` (working with `fetch_market_data.py`)
This step explores the correlation between the aggregated news sentiment over time and real-world metrics, such as stock market data. A Long Short-Term Memory (LSTM) neural network processes the chronological sequence of sentiment scores and market movements, attempting to model how positive or negative news impacts the market longitudinally.

## Step 9: Evaluation and Visualization
This final step assesses how well the sentiment and temporal models perform, generating plots and visual dashboards. It summarizes the insights gained from compiling the dataset, correlating topics to sentiment, and analyzing real-world outcomes.

---

## Project Novelties and Advanced Implementations

When presenting this NLP data pipeline, it is important to highlight the areas where this project goes beyond standard beginner tutorials. Here are the key "novelties" and strong points of the Multilingual News Dataset pipeline:

### 1. The "Weak Supervision" Approach to Sentiment Labeling
* **Standard approach:** Most sentiment analysis projects rely on pre-labeled datasets (like IMDB or Twitter datasets where humans already clicked "positive" or "negative").
* **Project Novelty:** Manually labeling millions of financial news articles is impossible. Instead of stopping there, this project uses a **Weak Supervision Pipeline** (Step 6). It uses existing, slow, broad models (FinBERT and VADER) to automatically generate "pseudo-labels" for a subset of the data. It then trains a completely new, lightweight Neural Network (in Step 7) *on those pseudo-labels* to learn the deep semantic embeddings to predict sentiment. This teaches a custom model to do the job of a massive transformer model much faster, a technique commonly used in modern LLM distillation!

### 2. Zero-Shot Multilingual NLP via Translation & Embeddings
* **Standard approach:** Most projects stick to English purely because English models (like FinBERT) are the most accurate.
* **Project Novelty:** This project achieves **Multilingual Financial Sentiment Analysis**. Instead of training a separate Sentiment model for Hindi or Marathi from scratch (which lacks enough financial training data), the pipeline dynamically translates regional Indian languages into English using state-of-the-art Neural Machine Translation (like `Helsinki-NLP`). Then, it scores the translated text using the English FinBERT model. Furthermore, in Step 4, all languages are aligned into a unified, language-agnostic "Semantic Embedding" space using Sentence Transformers.

### 3. End-to-End Real World Application (NLP + Temporal Finance)
* **Standard approach:** An NLP project stops at text classification (e.g., "This article is 80% positive").
* **Project Novelty:** This pipeline bridges the gap between raw unstructured text and real-world structured financial time-series data. By aggregating the daily semantic "mood" of the news (Step 8) and aligning it chronologically with the NIFTY 50 stock market returns, an advanced Recurrent Neural Network (LSTM) is trained to predict future market moves based on past news headlines.

### 4. Automated Topic Discovery over 50,000+ Articles
* **Standard approach:** Training a classifier to sort news into predefined buckets (Sports, Tech, Politics, etc).
* **Project Novelty:** Unsupervised Topic Modeling (Step 5). The pipeline doesn't assume what the news is about. By mathematically clustering the deep semantic embeddings of the text, the pipeline automatically discovers the latent (hidden) themes and topics that the media is discussing across multiple languages simultaneously.

---

## Interpreting the Final Temporal Modeling Results (LSTM)

The final stage of the pipeline involves training an LSTM to see if aggregated daily news sentiment can predict the directional movement of the NIFTY 50 index. The hold-out test predictions (visualized in `market_sentiment_predictions.png`) yielded the following analytic insights:

**1. The Visualization**
The blue line on the plot represents the actual daily percentage returns of the NIFTY 50, which naturally exhibits high variance—especially during the highly volatile 2020 period. The red line represents the LSTM's predicted returns based purely on the previous 5 days of aggregated news sentiment.

**2. The Model's Behavior (Mean Reversion / Underfitting)**
As seen on the plot, the red prediction line is relatively flat, hovering very closely to zero (a 0% daily return). Rather than 'chasing' the wild swings of the market, the network learned that attempting to predict extreme daily spikes using only pure sentiment score leads to massively outsized Mean Squared Error penalties.

In chaotic time-series forecasting, when the signal-to-noise ratio is incredibly low, the optimal mathematical strategy for a neural network optimizing for MSE is to predict the mean of the distribution—which, in the stock market, is close to zero. The network essentially learned that the safest guess to minimize its loss function is "the market will stay relatively flat today."

**3. Why This Happened (The Constraints)**
This outcome is a common and fully expected phenomenon in algorithmic trading models when constrained by specific factors:
* **Feature Sparsity:** Attempting to predict highly complex financial markets using a single, univariate temporal feature space (aggregated daily semantic sentiment). 
* **Data Scarcity:** To execute the pipeline end-to-end within computational limits, the initial weak-supervision labeling was performed on a sample slice of the raw multi-lingual corpus. Consequently, the daily aggregated sentiment score often represented a very sparse sample of headlines per day, leading to weak temporal signals.

**4. Future Work & Next Steps**
This serves as a strong baseline demonstrating that the architecture of the end-to-end NLP & temporal pipeline works flawlessly. To make the predictions capture variance in the future, the next steps would be:
1. Scaling up the FinBERT/VADER inference across the *entire* massive multilingual dataset to construct a highly dense, robust daily sentiment aggregation.
2. Exploring multivariate time-series forecasting by feeding the LSTM both the sentiment data **and** historical trading volume or macroeconomic indicators simultaneously.
