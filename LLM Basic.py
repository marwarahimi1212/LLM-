# AG News classification with DistilBERT (fine-tuning)
# Install once:  pip install torch transformers scikit-learn pandas pyarrow
# Tip: run on Google Colab with a GPU (Runtime > Change runtime type > T4 GPU).

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report

# ---------------------------------------------------------------
# STEP 1: Load the data with Pandas
# ---------------------------------------------------------------
train_df = pd.read_parquet(
    r"C:\Users\nor\Desktop\Data Science\LLM\train-00000-of-00001.parquet"
)

test_df = pd.read_parquet(
    r"C:\Users\nor\Desktop\Data Science\LLM\test-00000-of-00001.parquet"
)

# ---------------------------------------------------------------
# STEP 2: Explore the data
# ---------------------------------------------------------------
label_names = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
print("Train shape:", train_df.shape)
print(train_df.head())
print(train_df["label"].value_counts())          # 30,000 per class = balanced
print("Missing values:\n", train_df.isna().sum())
print("Average words per article:", train_df["text"].str.split().str.len().mean())

# The raw text contains '\' characters where line breaks were. Replace them with spaces.
train_df["text"] = train_df["text"].str.replace("\\", " ", regex=False)
test_df["text"] = test_df["text"].str.replace("\\", " ", regex=False)

# ---------------------------------------------------------------
# STEP 3: Split into training and testing sets
# ---------------------------------------------------------------
# Full data = 120,000 rows. For a quick run we take a smaller sample.
# Increase these numbers if you have a GPU and more time.
TRAIN_SIZE = 8000
TEST_SIZE = 2000

small_train, _ = train_test_split(
    train_df, train_size=TRAIN_SIZE, stratify=train_df["label"], random_state=42
)
small_test, _ = train_test_split(
    test_df, train_size=TEST_SIZE, stratify=test_df["label"], random_state=42
)
print("Using", len(small_train), "train rows and", len(small_test), "test rows")

# ---------------------------------------------------------------
# STEP 4: Load the pretrained model
# ---------------------------------------------------------------
MODEL_NAME = "distilbert-base-uncased"
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=4          # new classification layer with 4 outputs
)
model.to(device)

# ---------------------------------------------------------------
# STEP 5: Load the tokenizer and tokenize
# ---------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

MAX_LEN = 64   # most articles are ~38 words, so 64 tokens covers nearly all of them


def tokenize(texts):
    return tokenizer(
        list(texts),
        padding="max_length",   # add [PAD] so every sentence has the same length
        truncation=True,        # cut sentences longer than MAX_LEN
        max_length=MAX_LEN,
        return_tensors="pt",
    )


train_enc = tokenize(small_train["text"])
test_enc = tokenize(small_test["text"])

# Look at one example to understand the output
print(tokenizer.convert_ids_to_tokens(train_enc["input_ids"][0]))
print(train_enc["attention_mask"][0])    # 1 = real token, 0 = padding

train_labels = torch.tensor(small_train["label"].values)
test_labels = torch.tensor(small_test["label"].values)

train_data = TensorDataset(train_enc["input_ids"], train_enc["attention_mask"], train_labels)
test_data = TensorDataset(test_enc["input_ids"], test_enc["attention_mask"], test_labels)

train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
test_loader = DataLoader(test_data, batch_size=32)

# ---------------------------------------------------------------
# STEP 6: Fine-tune the model
# ---------------------------------------------------------------
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
EPOCHS = 2

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for input_ids, attention_mask, labels in train_loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss          # how wrong the model is

        optimizer.zero_grad()        # clear old gradients
        loss.backward()              # compute new gradients
        optimizer.step()             # update the weights

        total_loss += loss.item()
    print(f"Epoch {epoch + 1}/{EPOCHS} - average loss: {total_loss / len(train_loader):.4f}")

# ---------------------------------------------------------------
# STEP 7: Evaluate (Accuracy, Precision, Recall, F1)
# ---------------------------------------------------------------
model.eval()
all_preds, all_true = [], []

with torch.no_grad():                # no learning during evaluation
    for input_ids, attention_mask, labels in test_loader:
        outputs = model(
            input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)
        )
        preds = torch.argmax(outputs.logits, dim=1)   # pick the highest score
        all_preds.extend(preds.cpu().tolist())
        all_true.extend(labels.tolist())

accuracy = accuracy_score(all_true, all_preds)
precision, recall, f1, _ = precision_recall_fscore_support(
    all_true, all_preds, average="weighted"
)
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")
print(classification_report(all_true, all_preds, target_names=list(label_names.values())))

# ---------------------------------------------------------------
# STEP 8: Test on new sentences
# ---------------------------------------------------------------
new_sentences = [
    "The president met foreign leaders to discuss the peace agreement.",
    "Real Madrid won the championship after a last-minute goal.",
    "Stock markets fell as oil prices and inflation worries grew.",
    "Scientists released a new chip that makes AI models faster.",
]

enc = tokenizer(new_sentences, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
model.eval()
with torch.no_grad():
    logits = model(
        input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device)
    ).logits
probs = torch.softmax(logits, dim=1)

for sentence, p in zip(new_sentences, probs):
    idx = int(torch.argmax(p))
    print(f"{sentence}\n  -> {label_names[idx]} ({p[idx].item() * 100:.1f}%)\n")