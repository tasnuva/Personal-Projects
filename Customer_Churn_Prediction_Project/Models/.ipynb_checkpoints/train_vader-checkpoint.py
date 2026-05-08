# vader_baseline.py

import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk


nltk.download('vader_lexicon')


df = pd.read_csv("data/processed/sentiment_sample.csv")

print("Sample Data:\n", df.head())


# Initializing VADER

sia = SentimentIntensityAnalyzer()


# This function converts vader Scores to binary label,  >= 0 → positive (0),  < 0 → negative (1)

def get_vader_label(text):
    scores = sia.polarity_scores(str(text))
    compound = scores['compound']
    return 0 if compound >= 0 else 1

# Apply to dataset to get predictions of the labels
df["vader_pred"] = df["review_text"].apply(get_vader_label)


# Evaluation Metrics 

from sklearn.metrics import classification_report, accuracy_score
#Compares vader_pred with actual label
print("\nVADER Classification Report:\n")
print(classification_report(df["label"], df["vader_pred"]))

print("Accuracy:", accuracy_score(df["label"], df["vader_pred"]))