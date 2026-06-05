import pandas as pd
import numpy as np
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# Ensure NLTK assets are downloaded locally
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

print(" Step 1: Loading and handling missing values...")
df = pd.read_csv("data_to_be_cleansed.csv")

# 1. Combine title and text safely (filling missing text with empty space)
df['text'] = df['text'].fillna('')
df['title'] = df['title'].fillna('')
df['combined_content'] = df['title'] + " " + df['text']

# ==========================================
# TEXT PREPROCESSING PIPELINE
# ==========================================
print(" Step 2: Running text preprocessing pipeline...")
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english')) - {'i', 'me', 'my', 'myself', 'not', 'no', 'never', 'don', "don't"}

def clean_text(text):
    text = str(text).lower()
    # Remove URLs, user handles, and hashtag symbols
    text = re.sub(r"http\s+|www\S+|https\S+|@\w+|#", "", text)
    # Remove system text leftovers often found in raw reddit dumps
    text = re.sub(r"\[deleted\]|\[removed\]", "", text)
    
    tokens = word_tokenize(text)
    # Lemmatize and clean words
    cleaned_tokens = [
        lemmatizer.lemmatize(word) 
        for word in tokens 
        if word not in stop_words and word.isalpha()
    ]
    return " ".join(cleaned_tokens)

# Apply cleaning to the combined text
df['cleaned_content'] = df['combined_content'].apply(clean_text)

# Drop rows that became completely empty after cleaning
df = df[df['cleaned_content'] != ""]
# ==========================================
# TRAIN / TEST SPLIT & EXTRACTION
# ==========================================
print(" Step 3: Engineering features and splitting data...")
X = df['cleaned_content']
y = df['target']

# 80% Training, 20% Testing (Stratified to keep perfect class balances)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature Extraction using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000, sublinear_tf=True, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ==========================================
# MODEL EVALUATION (BASELINE)
# ==========================================
print(" Step 4: Training multi-class baseline classifier...")
baseline_model = LogisticRegression(max_iter=1000, random_state=42)
baseline_model.fit(X_train_tfidf, y_train)

# Predictions
y_pred = baseline_model.predict(X_test_tfidf)

# Class mappings for your report display
class_names = ['Stress (0)', 'Depression (1)', 'Bipolar (2)', 'Personality (3)', 'Anxiety (4)']

print("\n === BASELINE MODEL CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred, target_names=class_names))