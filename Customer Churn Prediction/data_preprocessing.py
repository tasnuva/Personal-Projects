

import pandas as pd
import os

# ---------------------------
# Data Loading
# ---------------------------
def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the Amazon reviews dataset from a TSV or CSV file.
    """
    if filepath.endswith(".tsv"):
        df = pd.read_csv(filepath, sep='\t', low_memory=False)
    else:
        df = pd.read_csv(filepath, low_memory=False)
    return df


# ---------------------------
# Cleaning
# ---------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop unnecessary columns and remove rows with missing review text or ratings.
    """
    # Drop marketplace column (all reviews are from the US)
    df = df.drop(columns=['marketplace'], errors='ignore')

    # Keep only text-based reviews
    df = df.dropna(subset=['review_body', 'star_rating'])

    # Optionally rename columns for simplicity
    df = df.rename(columns={
        'review_body': 'review_text',
        'star_rating': 'rating',
        'helpful_votes': 'helpful_votes',
        'product_id': 'product_id'
    })

    return df


# ---------------------------
# Churn Risk Labeling
# ---------------------------
def label_churn(df: pd.DataFrame, rating_threshold: int = 2) -> pd.DataFrame:
    """
    Label reviews as high-risk or low-risk based on rating threshold.
    Optionally, sentiment analysis can be added later.
    """
    df['churn_risk'] = df['rating'].apply(lambda x: 'high_risk' if x <= rating_threshold else 'low_risk')
    return df


# ---------------------------
# Truncate Reviews
# ---------------------------
def truncate_reviews(df: pd.DataFrame, max_length: int = 400) -> pd.DataFrame:
    """
    Truncate long reviews to a maximum number of characters for LLM input.
    """
    df['review_text'] = df['review_text'].apply(lambda x: x[:max_length])
    return df


# ---------------------------
# Filter High-Risk Reviews
# ---------------------------
def filter_high_risk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return only high-risk reviews.
    """
    return df[df['churn_risk'] == 'high_risk'].copy()


# ---------------------------
# Save Processed Data
# ---------------------------
def save_processed(df: pd.DataFrame, output_path: str):
    """
    Save the processed dataframe as CSV.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}")


# ---------------------------
# Full Preprocessing Pipeline
# ---------------------------
def preprocess_pipeline(input_path: str, output_path: str, rating_threshold: int = 2, truncate_len: int = 400):
    """
    Full preprocessing pipeline: load -> clean -> label -> truncate -> save
    """
    df = load_data(input_path)
    df = clean_data(df)
    df = label_churn(df, rating_threshold)
    df = truncate_reviews(df, truncate_len)
    save_processed(df, output_path)
    return df


# ---------------------------
# Example usage (if run directly)
# ---------------------------
if __name__ == "__main__":
    INPUT_PATH = "data/raw/amazon_reviews_us_Electronics_v1_00.tsv"
    OUTPUT_PATH = "data/processed/processed_reviews.csv"

    df_processed = preprocess_pipeline(INPUT_PATH, OUTPUT_PATH)
    print(df_processed.head())
