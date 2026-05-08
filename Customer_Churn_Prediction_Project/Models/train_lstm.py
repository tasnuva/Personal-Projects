import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from collections import Counter
import os
import pickle


MAX_LEN = 100
VOCAB_SIZE = 10000



# Tokenize each word, adds padding, and constructs a vocabulary based on the most frequent words and puts words not present in the vocab into a special unknown token

def tokenize(text):
    return text.split()


def build_vocab(texts):
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))

    vocab = {word: i+2 for i, (word, _) in enumerate(counter.most_common(VOCAB_SIZE))}
    vocab["<PAD>"] = 0
    vocab["<UNK>"] = 1
    return vocab


def encode(text, vocab):
    return [vocab.get(word, 1) for word in tokenize(text)]


def pad(seq):
    if len(seq) < MAX_LEN:
        return seq + [0]*(MAX_LEN - len(seq))
    return seq[:MAX_LEN]



# Dataset Class

class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.X = [pad(encode(text, vocab)) for text in texts]
        self.y = labels

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X[idx]),
            torch.tensor(self.y[idx], dtype=torch.float32)
        )



# LSTM Model

class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.3)

        self.fc = nn.Linear(hidden_dim * 2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x)

        _, (hidden, _) = self.lstm(x)
        # Concatenate forward + backward
        hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)

        x = self.dropout(hidden)
        x = self.fc(x)

        return self.sigmoid(x)





# Training

if __name__ == "__main__":

    print(" Starting LSTM training...\n")
    DATA_PATH = "data/processed/sentiment_sample.csv"
    df = pd.read_csv(DATA_PATH).sample(200000, random_state=42)
    texts = df["review_text"].tolist()
    labels = df["label"].tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    vocab = build_vocab(X_train)
    train_dataset = TextDataset(X_train, y_train, vocab)
    test_dataset = TextDataset(X_test, y_test, vocab)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64)
    model = LSTMModel(len(vocab))
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)

  
    EPOCHS = 5

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()

            outputs = model(X_batch).squeeze()
            loss = criterion(outputs, y_batch)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * X_batch.size(0)

        avg_loss = total_loss / len(train_dataset)
        print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")

   
    
    
    model.eval()
    preds = []
    true = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            outputs = model(X_batch).squeeze()
            preds.extend((outputs > 0.5).int().tolist())
            true.extend(y_batch.int().tolist())

    from sklearn.metrics import classification_report

    print("\nLSTM Classification Report:\n")
    print(classification_report(true, preds))

   
    os.makedirs("models", exist_ok=True)

    torch.save(model.state_dict(), "models/lstm_model.pt")

    with open("models/vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)

    print("\n LSTM model and vocab saved!")