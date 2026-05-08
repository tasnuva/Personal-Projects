import pandas as pd

INPUT_PATH = "data/processed/sentiment_dataset.csv"
OUTPUT_PATH = "data/processed/sentiment_sample.csv"

" The sentiment dataset builder class contained roughly 2.8M samples so the model training could have taken a much longer time. Additionally there were 2.3M positive labels 0 and 5 hundred thousands negative labels 1, so it created a huge class imbalance, which could be bad for the model. This code here samples the dataset into 125000 samples per class and creates a well-balanced shortened version. 
SAMPLES_PER_CLASS = 125000


def create_sample():

    df = pd.read_csv(INPUT_PATH)

    pos = df[df["label"] == 0].sample(SAMPLES_PER_CLASS, random_state=42)
    neg = df[df["label"] == 1].sample(SAMPLES_PER_CLASS, random_state=42)

    sampled = pd.concat([pos, neg]).sample(frac=1, random_state=42)

    sampled.to_csv(OUTPUT_PATH, index=False)

    print("Sample dataset created:", len(sampled))


if __name__ == "__main__":
    create_sample()