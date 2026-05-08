import pandas as pd


INPUT_PATH = "data/processed/processed_reviews.csv"
OUTPUT_PATH = "data/processed/sentiment_dataset.csv"
""" 
This code here creates a sentiment dataset from the processed reviews dataset where it keeps only the high-risk ratings(ratings 1/2) renames the column as 'label' and keeps only two relevant columns 'label' and 'review_text' for the dataset, and also removes extremely short reviews for example: "bad", "good" or "ok" that doesn't provide much context regarding the reviews. 
"""

def build_sentiment_dataset():

    df = pd.read_csv(INPUT_PATH)

    # remove missing text
    df = df.dropna(subset=["review_text"])

    # remove neutral reviews
    df = df[df["rating"] != 3]

    # create label
    df["label"] = df["rating"].apply(
        lambda x: 1 if x <= 2 else 0
    )

    # keep only required columns
    sentiment_df = df[["review_text", "label"]]

    # remove extremely short reviews
    sentiment_df = sentiment_df[
        sentiment_df["review_text"].str.len() > 2
    ]

    sentiment_df.to_csv(OUTPUT_PATH, index=False)

    print("Sentiment dataset created.")
    print("Total samples:", len(sentiment_df))
    




if __name__ == "__main__":
    build_sentiment_dataset()

#df = pd.read_csv("data/processed/sentiment_dataset.csv") #optional code to view the sentiment dataset

#print(df.head())
#print(df["label"].value_counts())