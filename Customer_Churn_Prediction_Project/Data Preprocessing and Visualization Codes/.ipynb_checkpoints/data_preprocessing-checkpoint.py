

import pandas as pd
import os
import re


# This Function is used for loading the raw dataset, it contained rows with extra tabs, so a more tolerant parser and skip rows were added

def load_data(filepath):
    df = pd.read_csv(
        filepath,
        sep='\t',
        engine='python',       # more tolerant parser to handle rows with extra tabs
        on_bad_lines='skip'    # skip malformed rows
    )
    return df

def normalize_text(text):
    """
    Basic text normalization for NLP models.
    """
    
    text = text.lower()  # lowercase
    
    text = re.sub(r"http\S+", "", text)  # remove URLs
    
    text = re.sub(r"[^a-zA-Z\s]", "", text)  # remove punctuation and numbers
    
    text = re.sub(r"\s+", " ", text).strip()  # remove extra spaces
    
    return text



# This function here removes the redundant columns and renames the relevant columns 

def clean_data(df: pd.DataFrame) -> pd.DataFrame:

    df = df.drop(columns=['marketplace'], errors='ignore')

    df = df.dropna(subset=['review_body', 'star_rating'])

    df = df.rename(columns={
        'review_body': 'review_text',
        'star_rating': 'rating',
        'helpful_votes': 'helpful_votes',
        'product_id': 'product_id'
    })

    # remove extremely short reviews
    df = df[df["review_text"].str.len() > 2]

    # normalize text
    df["review_text"] = df["review_text"].apply(normalize_text)

    return df


# Churn Risk Labeling function labels reviews as high-risk or low-risk based on the rating threshold (ex: rating 1/2 high risk, rating 3/4/5 low risk

def label_churn(df: pd.DataFrame, rating_threshold: int = 2) -> pd.DataFrame:
  
    df['churn_risk'] = df['rating'].apply(lambda x: 'high_risk' if x <= rating_threshold else 'low_risk')
    return df



# Truncate Reviews to a maximum number of characters. 

def truncate_reviews(df: pd.DataFrame, max_length: int = 400) -> pd.DataFrame:
  
    df['review_text'] = df['review_text'].apply(lambda x: x[:max_length])
    return df



# Save the Processed Data

def save_processed(df: pd.DataFrame, output_path: str):
    """
    Save the processed dataframe as CSV.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}")



# Full Preprocessing Pipeline load -> clean -> label -> truncate -> save

def preprocess_pipeline(input_path: str, output_path: str, rating_threshold: int = 2, truncate_len: int = 400):
   
    df = load_data(input_path)
    df = clean_data(df)
    df = label_churn(df, rating_threshold)
    df = truncate_reviews(df, truncate_len)
    save_processed(df, output_path)
    return df



if __name__ == "__main__":
    INPUT_PATH = "data/raw/amazon_reviews_us_Electronics_v1_00.tsv"
    OUTPUT_PATH = "data/processed/processed_reviews.csv"

    df_processed = preprocess_pipeline(INPUT_PATH, OUTPUT_PATH)
    print(df_processed.head())

#df = pd.read_csv("data/processed/processed_reviews.csv") #to view the dataset(optional)

#print(df.head())
#print(df["label"].value_counts())
