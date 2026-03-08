import pandas as pd
import numpy as np
from pathlib import Path
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification, AutoModelForSeq2SeqLM
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from tqdm import tqdm
import argparse

# Paths
BASE_DIR = Path(__file__).parent
INPUT_WITH_TOPICS = BASE_DIR / "data" / "processed" / "news_with_topics.parquet"
INPUT_WITH_EMBEDDINGS = BASE_DIR / "data" / "processed" / "news_multilingual_with_embeddings.parquet"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "news_with_weak_sentiment.parquet"

def get_input_path():
    if INPUT_WITH_TOPICS.exists():
        return str(INPUT_WITH_TOPICS)
    return str(INPUT_WITH_EMBEDDINGS)

def setup_vader():
    try:
        nltk.data.find('vader_lexicon')
    except LookupError:
        nltk.download('vader_lexicon')
    return SentimentIntensityAnalyzer()

def setup_finbert(device):
    print("Loading FinBERT...")
    model_name = "ProsusAI/finbert"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    return pipeline("text-classification", model=model, tokenizer=tokenizer, device=0 if device=="cuda" else -1)

def load_translation_pipeline(src_lang, target_lang='en', device="cpu"):
    # Model mapping
    model_map = {
        'hi': 'Helsinki-NLP/opus-mt-hi-en',
        'mr': 'Helsinki-NLP/opus-mt-mr-en',
        'te': 'facebook/nllb-200-distilled-600M' # Helsinki doesn't have te-en
    }
    
    model_name = model_map.get(src_lang)
    if not model_name:
        print(f"No specific model found for {src_lang}, trying multilingual...")
        model_name = "facebook/nllb-200-distilled-600M"

    try:
        print(f"Loading translation model: {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
        
        # NLLB requires specific src_lang code
        src_lang_code = {
            'hi': 'hin_Deva',
            'mr': 'mar_Deva',
            'te': 'tel_Telu',
            'en': 'eng_Latn'
        }.get(src_lang, src_lang)
        
        target_lang_code = 'eng_Latn'
        
        return pipeline("translation", model=model, tokenizer=tokenizer, src_lang=src_lang_code, tgt_lang=target_lang_code, device=0 if device=="cuda" else -1)
    except Exception as e:
        print(f"Failed to load translation model for {src_lang}: {e}")
        return None

def generate_sentiment_labels(args):
    input_path = get_input_path()
    print(f"Loading data from {input_path}...")
    df = pd.read_parquet(input_path)
    
    # Sample for testing
    if args.sample:
        print(f"Sampling {args.sample} rows...")
        df = df.sample(args.sample, random_state=42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1. VADER (Lexicon based) - English only initially
    print("Running VADER on English text...")
    sia = setup_vader()
    
    def get_vader_score(text, lang):
        if lang == 'en' and isinstance(text, str):
            return sia.polarity_scores(text)['compound']
        return None 

    df['vader_score'] = df.apply(lambda x: get_vader_score(x['text_clean'], x['language']), axis=1)

    # 2. FinBERT (English only)
    print("Running FinBERT on English text...")
    finbert = setup_finbert(device)
    
    # Filter English
    en_mask = df['language'] == 'en'
    en_texts = df.loc[en_mask, 'text_clean'].astype(str).tolist()
    
    if en_texts:
        # Batch processing
        batch_size = 32
        finbert_scores = []
        
        for i in range(0, len(en_texts), batch_size):
            batch = en_texts[i:i+batch_size]
            results = finbert(batch, truncation=True, max_length=512)
            
            for res in results:
                val = 0
                if res['label'] == 'positive':
                    val = res['score']
                elif res['label'] == 'negative':
                    val = -res['score']
                finbert_scores.append(val)
        
        df.loc[en_mask, 'finbert_score'] = finbert_scores
    else:
        df['finbert_score'] = np.nan

    # 3. Translation & Sentiment for Non-English
    if not args.skip_translation:
        langs = ['hi', 'mr', 'te']
        for lang in langs:
            lang_mask = df['language'] == lang
            texts = df.loc[lang_mask, 'text_clean'].astype(str).tolist()
            
            if not texts:
                continue
                
            print(f"Processing {lang} ({len(texts)} rows)...")
            translator = load_translation_pipeline(lang, 'en', device)
            
            if translator:
                translated_texts = []
                batch_size = 16 # Smaller batch for translation
                
                print(f"Translating {lang} to English...")
                for i in tqdm(range(0, len(texts), batch_size)):
                    batch = texts[i:i+batch_size]
                    # Provide source lang hint if needed/supported (Helsinki usually doesn't need it if model is specific)
                    # Truncation is important
                    results = translator(batch, max_length=512, truncation=True)
                    translated_texts.extend([r['translation_text'] for r in results])
                
                # Store translated text? Optional.
                # df.loc[lang_mask, 'translated_text'] = translated_texts
                
                # Run VADER on translated
                print(f"Running VADER on translated {lang}...")
                vader_scores = [sia.polarity_scores(t)['compound'] for t in translated_texts]
                df.loc[lang_mask, 'vader_score'] = vader_scores
                
                # Run FinBERT on translated
                print(f"Running FinBERT on translated {lang}...")
                finbert_scores = []
                for i in range(0, len(translated_texts), 32):
                    batch = translated_texts[i:i+32]
                    results = finbert(batch, truncation=True, max_length=512)
                    for res in results:
                        val = 0
                        if res['label'] == 'positive':
                            val = res['score']
                        elif res['label'] == 'negative':
                            val = -res['score']
                        finbert_scores.append(val)
                df.loc[lang_mask, 'finbert_score'] = finbert_scores

                # Cleanup to free VRAM
                del translator
                torch.cuda.empty_cache()

    print(f"Saving to {OUTPUT_PATH}...")
    df.to_parquet(OUTPUT_PATH, index=False)
    print("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-translation", action="store_true", help="Skip translation of non-English text")
    parser.add_argument("--sample", type=int, default=None, help="Run on a sample of N rows")
    args = parser.parse_args()
    
    generate_sentiment_labels(args)
