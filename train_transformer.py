import os
import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

# Enforce clean CPU device targeting
device = "cpu"
print(f"Running pipeline using device hardware: {device.upper()}")

print("Step 1: Loading and preparing local dataset...")
file_path = "data_to_be_cleansed.csv" 
df = pd.read_csv(file_path)

# Handle missing values and combine Title + Text
df['text'] = df['text'].fillna('')
df['title'] = df['title'].fillna('')
df['combined_content'] = df['title'] + " " + df['text']

# Drop empty rows
df = df[df['combined_content'].str.strip() != ""]
df = df.rename(columns={'target': 'label'})

# 80/20 Stratified Split to preserve class balances
train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df['label']
)

# Convert to Hugging Face Datasets
train_dataset = Dataset.from_pandas(train_df[['combined_content', 'label']].reset_index(drop=True))
test_dataset = Dataset.from_pandas(test_df[['combined_content', 'label']].reset_index(drop=True))

# ==========================================
# DISTILBERT TOKENIZATION (CPU OPTIMIZED)
# ==========================================
print("Step 2: Initializing DistilBERT Tokenizer...")
MODEL_NAME = "./distilbert_local"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    # Truncating to 128 keeps the token matrix small enough for CPU RAM
    return tokenizer(examples['combined_content'], truncation=True, padding="max_length", max_length=128)

print("Mapping tokenization arrays across text slices...")
tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_test = test_dataset.map(tokenize_function, batched=True)

# ==========================================
# CONFIGURING PERFORMANCE METRICS
# ==========================================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='macro', zero_division=0)
    acc = accuracy_score(labels, predictions)
    return {'accuracy': acc, 'f1': f1, 'precision': precision, 'recall': recall}

# ==========================================
# MODEL INITIALIZATION & TRAINING
# ==========================================
print("Step 3: Downloading Full DistilBERT Architecture...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=5)

# Setup training configurations fine-tuned for CPU execution limits
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=3e-5,                  
    per_device_train_batch_size=8,        # Small batch size prevents local memory exhaustion
    per_device_eval_batch_size=8,
    num_train_epochs=2,                  # 2 epochs keeps the CPU runtime manageable while updating weights
    weight_decay=0.01,
    eval_strategy="epoch",         
    save_strategy="epoch",
    load_best_model_at_end=True,         
    metric_for_best_model="f1",
    logging_steps=50,
    use_cpu=True,                         # Explicitly commands the engine to calculate on CPU
    report_to="none"                     
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    compute_metrics=compute_metrics,
)

print("Launching DistilBERT Fine-Tuning Execution Loop on CPU...")
print("Note: This will take some time to run through the text matrices. Please let it run undisturbed.")
trainer.train()

# ==========================================
# EXPORTING THE WEB-READY ARTIFACTS
# ==========================================
print("Exporting final optimized weights for web app interface...")
OUTPUT_DIR = "./mental_health_transformer"
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Success! Local model weights saved to directory: {OUTPUT_DIR}")