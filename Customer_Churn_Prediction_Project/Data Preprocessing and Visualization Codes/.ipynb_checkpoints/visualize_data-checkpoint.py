import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from wordcloud import WordCloud
import numpy as np
import os


SAVE_DIR = "figures"
os.makedirs(SAVE_DIR, exist_ok=True)


df = pd.read_csv("data/processed/sentiment_sample.csv")

print("Sample Data:\n", df.head())
print("\nLabel Distribution:\n", df["label"].value_counts())




# Review Length Analysis shows the length distribution of words in reviews, explicitly showing the distribution of short or long reviews in the dataset

df["review_length"] = df["review_text"].apply(lambda x: len(str(x).split()))

plt.figure()
plt.hist(df["review_length"], bins=50)
plt.title("Review Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(f"{SAVE_DIR}/review_length_distribution.png")
plt.show()


# Review Length vs Sentiment, shows a boxplot of comparison between the review length and the sentiment expressed in it

plt.figure()
sns.boxplot(x="label", y="review_length", data=df)
plt.xticks([0,1], ["Positive", "Negative"])
plt.title("Review Length vs Sentiment")
plt.tight_layout()
plt.savefig(f"{SAVE_DIR}/review_length_vs_sentiment.png")
plt.show()





# Top Words

def get_top_words(texts, n=10):
    stopwords = set(ENGLISH_STOP_WORDS)
    words = " ".join(texts.astype(str)).split()
    words = [w for w in words if w not in stopwords and len(w) > 2]
    return Counter(words).most_common(n)

pos_words = get_top_words(df[df["label"] == 0]["review_text"])
neg_words = get_top_words(df[df["label"] == 1]["review_text"])

print("\nTop Positive Words:", pos_words)
print("Top Negative Words:", neg_words)


# TF-IDF

vectorizer = TfidfVectorizer(max_features=1000, stop_words="english")
X = vectorizer.fit_transform(df["review_text"].astype(str))
feature_names = np.array(vectorizer.get_feature_names_out())

labels = df["label"].values

pos_mean = X[labels == 0].mean(axis=0).A1
neg_mean = X[labels == 1].mean(axis=0).A1

top_pos = feature_names[np.argsort(pos_mean)[-10:]]
top_neg = feature_names[np.argsort(neg_mean)[-10:]]

print("\nTop TF-IDF Positive Words:", top_pos)
print("Top TF-IDF Negative Words:", top_neg)


# Bigrams, shows the phrase level patter using bigram extraction

bigram_vectorizer = CountVectorizer(
    ngram_range=(2,2),
    stop_words="english",
    max_features=20
)

X_bigrams = bigram_vectorizer.fit_transform(df["review_text"].astype(str))
print("\nTop Bigrams:", bigram_vectorizer.get_feature_names_out())


# Word Cloud

text_neg = " ".join(df[df["label"] == 1]["review_text"].astype(str))

wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text_neg)

plt.figure(figsize=(10,5))
plt.imshow(wordcloud)
plt.axis("off")
plt.title("Negative Review Word Cloud")
plt.tight_layout()
plt.savefig(f"{SAVE_DIR}/wordcloud_negative.png")
plt.show()

