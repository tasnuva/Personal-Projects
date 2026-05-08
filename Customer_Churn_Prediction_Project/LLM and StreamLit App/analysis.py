import pandas as pd
import torch
import pickle
from llm_interface import query_llm





class LSTMModel(torch.nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = torch.nn.LSTM(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True   
        )
        self.fc = torch.nn.Linear(hidden_dim * 2, 1)  
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x)
        _, (hidden, _) = self.lstm(x)

        # Concatenate forward + backward
        hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)

        out = self.fc(hidden)
        return self.sigmoid(out)

# Loading vocab
with open("models/vocab.pkl", "rb") as f:
    vocab = pickle.load(f)

# Loading model
model = LSTMModel(len(vocab))
model.load_state_dict(torch.load("models/lstm_model.pt", map_location=torch.device("cpu")))
model.eval()



# Text Preprocessing

def encode_text(text, max_len=100):
    tokens = text.lower().split()
    encoded = [vocab.get(word, 1) for word in tokens]

    if len(encoded) < max_len:
        encoded += [0] * (max_len - len(encoded))
    else:
        encoded = encoded[:max_len]

    return torch.tensor(encoded)




# Sentiment Prediction
"""
This function performs inference using the trained LSTM model.
It takes raw review text(from the processed_review.csv file) as input, converts it into a fixed-length
numerical sequence using the model vocabulary, and feeds it into the LSTM to obtain a probability score.
A threshold of 0.5 is applied to convert the probability into a
binary label:
0 → positive (non-churn)
1 → negative (churn-risk)
The LSTM model outputs a probability score representing the likelihood of a review belonging to the negative class. A threshold of 0.5 is applied to convert this probability into a binary sentiment label for downstream analysis."""

def predict_sentiment(text):
    tensor = encode_text(text).unsqueeze(0)

    with torch.no_grad():
        output = model(tensor).item()

    return 1 if output > 0.5 else 0



def load_data(path):
    return pd.read_csv(path)



# Get High-Risk Reviews

 """This function filters reviews for a given product and uses the trained
 LSTM model to classify each review as positive or negative. It then
 selects only the negative (high-risk) reviews and returns the top N
 most relevant ones, optionally ranked by helpful votes. These reviews
 are used as input for further analysis by the LLM."""

def get_high_risk_reviews(df, product_id, top_n=10):
    product_df = df[df["product_id"] == product_id].copy()

    if product_df.empty:
        return []

    # Predict sentiment
    product_df["predicted"] = product_df["review_text"].apply(predict_sentiment)

    # Filter negative (high-risk)
    high_risk = product_df[product_df["predicted"] == 1]

    return high_risk["review_text"].head(top_n).tolist()



# This function is for building the question prompt and passing the high-risk reviews to the LLM for analysis

def build_prompt(reviews, question):
    review_text = "\n".join([f"- {r}" for r in reviews])

    prompt = f"""
You are a business analyst assistant.

Based ONLY on the following customer reviews, answer the question.

Reviews:
{review_text}

Question:
{question}

Respond in this format:
1. Direct Answer
2. Key Issues Identified
3. Business Recommendation
4. Confidence Level
"""

    return prompt



# This function takes the high-risk reviews, and the question passes it to the LLM via query_llm and produces an insightful analysis for churn risk based on the reviews  

def analyze_product(data_path, product_id, question):
    df = load_data(data_path)

    reviews = get_high_risk_reviews(df, product_id)

    if not reviews:
        return "No high-risk reviews found for this product."

    prompt = build_prompt(reviews, question)

    response = query_llm(prompt)

    return response



# Example Run

if __name__ == "__main__":
    DATA_PATH = "data/processed/processed_reviews.csv"

    product_id = input("Enter product ID: ")
    question = input("Ask a question: ")

    result = analyze_product(DATA_PATH, product_id, question)

    print("\n=== ANALYSIS RESULT ===\n")
    print(result)