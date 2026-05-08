import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import os


models = ["VADER", "Logistic Regression", "LSTM", "DistilBERT"]

accuracy = [0.71, 0.89, 0.92, 0.93]
recall_negative = [0.50, 0.89, 0.91, 0.94]  #recall for negative class (1)


SAVE_DIR = "figures"
os.makedirs(SAVE_DIR, exist_ok=True)


colors = ["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4"]


# Model Accuracy Comparison 

plt.figure(figsize=(8,5))

bars = plt.bar(models, accuracy, color=colors)

plt.title("Model Accuracy Comparison", fontsize=14)
plt.ylabel("Accuracy", fontsize=12)
plt.ylim(0, 1)


for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height + 0.01,
             f"{height:.2f}", ha='center', fontsize=10)

plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(f"{SAVE_DIR}/model_accuracy.png", dpi=300)
plt.show()


#  Recall Comparison 

plt.figure(figsize=(8,5))

bars = plt.bar(models, recall_negative, color=colors)

plt.title("Recall Comparison (Negative Class)", fontsize=14)
plt.ylabel("Recall", fontsize=12)
plt.ylim(0, 1)


bars[2].set_edgecolor('black')
bars[2].set_linewidth(2)


for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height + 0.01,
             f"{height:.2f}", ha='center', fontsize=10)

plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(f"{SAVE_DIR}/recall_comparison.png", dpi=300)
plt.show()


# Confusion Matrix of LSTM


# True labels
y_true = [0]*125000 + [1]*125000

# Predictions for class 0 (true = 0)
# TN = 115000, FP = 10000
y_pred_class0 = [0]*115000 + [1]*10000

# Predictions for class 1 (true = 1)
# FN = 8000, TP = 117000
y_pred_class1 = [0]*8000 + [1]*117000

# Combine
y_pred = y_pred_class0 + y_pred_class1

# Compute confusion matrix
cm = confusion_matrix(y_true, y_pred)

# Plot
plt.figure(figsize=(8,6))
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Positive Reviews (label: 0)", "Negative Reviews (label: 1)"]
)
disp.plot(cmap="Blues", values_format='d')
plt.xticks(fontsize=6)
plt.yticks(fontsize=6)
plt.title("LSTM Confusion Matrix", fontsize=14)
plt.tight_layout()

plt.savefig(f"{SAVE_DIR}/lstm_confusion_matrix.png", dpi=300)
plt.show()