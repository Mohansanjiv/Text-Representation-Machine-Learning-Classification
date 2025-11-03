
# # ===============================
# # 0. IMPORTS & CONFIG
# # ===============================
# import os
# import pandas as pd
# import numpy as np
# import re
# import string
# import time
# import matplotlib.pyplot as plt
# import seaborn as sns

# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
# from sklearn.naive_bayes import MultinomialNB, BernoulliNB
# from sklearn.linear_model import LogisticRegression
# from sklearn.svm import LinearSVC
# from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.metrics import (
#     accuracy_score, f1_score, confusion_matrix, classification_report, roc_auc_score
# )
# from sklearn.preprocessing import StandardScaler
# from scipy.sparse import hstack

# import nltk
# from nltk.corpus import stopwords
# from nltk.stem import WordNetLemmatizer
# from nltk.sentiment import SentimentIntensityAnalyzer

# import warnings
# warnings.filterwarnings("ignore")

# nltk.download("stopwords")
# nltk.download("wordnet")
# nltk.download("vader_lexicon")

# # ===============================
# # CONFIGURATION
# # ===============================
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# DATA_PATH = os.path.join(BASE_DIR, "../data/imdb_dataset.csv") 
# RESULTS_PATH = os.path.join(BASE_DIR, "../outputs/")
# os.makedirs(RESULTS_PATH, exist_ok=True)

# # ===============================
# # 1. DATA LOADING & PREPROCESSING
# # ===============================
# print("\n📥 Loading dataset...")
# df = pd.read_csv(DATA_PATH)
# df = df.sample(frac=1, random_state=42).reset_index(drop=True)
# print("Dataset shape:", df.shape)
# print(df.head())

# print("\n Class distribution:")
# print(df['sentiment'].value_counts())

# # ---------- Cleaning ----------
# lemmatizer = WordNetLemmatizer()
# stop_words = set(stopwords.words('english'))

# def clean_text(text):
#     text = str(text).lower()
#     text = re.sub(r'<.*?>', '', text)
#     text = re.sub(r'http\S+|www.\S+', '', text)
#     text = text.translate(str.maketrans('', '', string.punctuation))
#     words = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
#     return ' '.join(words)

# print("\n🧹 Cleaning texts (this may take a while)...")
# df["clean_text"] = df["review"].apply(clean_text)

# X = df["clean_text"]
# y = df["sentiment"].map({"positive": 1, "negative": 0})

# X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42, stratify=y)
# X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
# print(f" Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

# # ===============================
# # 2. TEXT VECTORIZATION
# # ===============================
# def vectorize_text(method="tfidf", ngram_range=(1,1), max_features=5000):
#     if method == "bow":
#         vectorizer = CountVectorizer(max_features=max_features, ngram_range=ngram_range, min_df=2, max_df=0.9)
#     elif method == "tfidf":
#         vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, sublinear_tf=True)
#     else:
#         raise ValueError("Unknown method")

#     X_train_vec = vectorizer.fit_transform(X_train)
#     X_val_vec = vectorizer.transform(X_val)
#     X_test_vec = vectorizer.transform(X_test)
#     print(f"🔠 Vectorization: {method.upper()} | N-gram {ngram_range} | Features={X_train_vec.shape[1]}")
#     return vectorizer, X_train_vec, X_val_vec, X_test_vec

# # ===============================
# # 3. MODEL TRAINING & EVALUATION
# # ===============================
# def train_and_evaluate(model, X_tr, y_tr, X_te, y_te, model_name="model"):
#     start = time.time()
#     model.fit(X_tr, y_tr)
#     train_time = time.time() - start
    
#     y_pred = model.predict(X_te)
#     acc = accuracy_score(y_te, y_pred)
#     f1 = f1_score(y_te, y_pred)
#     roc = roc_auc_score(y_te, y_pred)
#     print(f" {model_name} | Accuracy={acc:.4f} | F1={f1:.4f} | ROC={roc:.4f} | Time={train_time:.2f}s")
#     return {
#         "Model": model_name,
#         "Accuracy": acc,
#         "F1": f1,
#         "ROC-AUC": roc,
#         "Train Time": train_time
#     }

# # ===============================
# # 4. FEATURE ENGINEERING
# # ===============================
# sia = SentimentIntensityAnalyzer()

# def extract_custom_features(texts):
#     feats = []
#     for t in texts:
#         score = sia.polarity_scores(t)
#         words = t.split()
#         feats.append([
#             len(t), len(words), np.mean([len(w) for w in words]) if words else 0,
#             t.count("!"), sum(1 for c in t if c.isupper()), score["compound"]
#         ])
#     return np.array(feats)

# print("\n🧩 Extracting custom numeric features...")
# train_feats = extract_custom_features(X_train)
# val_feats = extract_custom_features(X_val)
# test_feats = extract_custom_features(X_test)

# scaler = StandardScaler()
# train_feats = scaler.fit_transform(train_feats)
# val_feats = scaler.transform(val_feats)
# test_feats = scaler.transform(test_feats)

# # ===============================
# # 5. RUN EXPERIMENTS
# # ===============================
# results = []

# # TF-IDF + Custom features
# vec, Xtr_vec, Xv_vec, Xte_vec = vectorize_text("tfidf", (1,2), 5000)
# Xtr_comb = hstack([Xtr_vec, train_feats])
# Xte_comb = hstack([Xte_vec, test_feats])

# models = {
#     "MultinomialNB": MultinomialNB(alpha=0.5),
#     "BernoulliNB": BernoulliNB(alpha=0.5),
#     "LogReg": LogisticRegression(max_iter=300),
#     "SVM": LinearSVC(max_iter=2000, C=1.0),
#     "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=20),
#     "XGBoost": GradientBoostingClassifier(n_estimators=200, learning_rate=0.1),
#     "KNN": KNeighborsClassifier(n_neighbors=5)
# }

# for name, model in models.items():
#     # Skip Naive Bayes models (they can’t handle negative values)
#     if "NB" in name:
#         print(f"⏭️  Skipping {name} (does not support negative values)")
#         continue
#     res = train_and_evaluate(model, Xtr_comb, y_train, Xte_comb, y_test, name)
#     results.append(res)


# # ===============================
# # 6. COMPARATIVE ANALYSIS
# # ===============================
# df_results = pd.DataFrame(results).sort_values("Accuracy", ascending=False)
# print("\n Final Results:")
# print(df_results)

# plt.figure(figsize=(8,4))
# sns.barplot(x="Model", y="Accuracy", data=df_results)
# plt.title("Model Comparison (Accuracy)")
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.savefig(os.path.join(RESULTS_PATH, "model_comparison_accuracy.png"))

# # ===============================
# # 7. CONFUSION MATRIX (BEST MODEL)
# # ===============================
# best_model_name = df_results.iloc[0]["Model"]
# best_model = models[best_model_name]
# y_pred_best = best_model.predict(Xte_comb)
# cm = confusion_matrix(y_test, y_pred_best)

# plt.figure(figsize=(5,4))
# sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
# plt.title(f"Confusion Matrix - {best_model_name}")
# plt.xlabel("Predicted")
# plt.ylabel("True")
# plt.tight_layout()
# plt.savefig(os.path.join(RESULTS_PATH, f"confusion_matrix_{best_model_name}.png"))

# print(f"\n Best Model: {best_model_name}")
# print(classification_report(y_test, y_pred_best))

# print("\n Assignment 3 pipeline completed successfully.")


# ===============================
# Assignment 3 - NLP Text Classification Pipeline
# ===============================

# ---------- IMPORTS ----------
import os
import pandas as pd
import numpy as np
import re
import string
import time
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report, roc_auc_score
)
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer

import warnings
warnings.filterwarnings("ignore")

# ---------- NLTK Downloads ----------
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("vader_lexicon")

# ---------- CONFIGURATION ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "../data/imdb_dataset.csv")
RESULTS_PATH = os.path.join(BASE_DIR, "../outputs/")
os.makedirs(RESULTS_PATH, exist_ok=True)

# ===============================
# 1. DATA LOADING & PREPROCESSING
# ===============================
print("\n📥 Loading dataset...")
df = pd.read_csv(DATA_PATH)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
print("Dataset shape:", df.shape)
print(df.head())

print("\n📊 Class distribution:")
print(df["sentiment"].value_counts())

# ---------- Cleaning ----------
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"http\S+|www.\S+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    return " ".join(words)

print("\n🧹 Cleaning texts (this may take a while)...")
df["clean_text"] = df["review"].apply(clean_text)

X = df["clean_text"]
y = df["sentiment"].map({"positive": 1, "negative": 0})

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)
print(f"✅ Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

# ===============================
# 2. TEXT VECTORIZATION
# ===============================
def vectorize_text(method="tfidf", ngram_range=(1, 1), max_features=5000):
    if method == "bow":
        vectorizer = CountVectorizer(
            max_features=max_features, ngram_range=ngram_range, min_df=2, max_df=0.9
        )
    elif method == "tfidf":
        vectorizer = TfidfVectorizer(
            max_features=max_features, ngram_range=ngram_range, sublinear_tf=True
        )
    else:
        raise ValueError("Unknown method")

    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)
    X_test_vec = vectorizer.transform(X_test)
    print(
        f"🔠 Vectorization: {method.upper()} | N-gram {ngram_range} | Features={X_train_vec.shape[1]}"
    )
    return vectorizer, X_train_vec, X_val_vec, X_test_vec

# ===============================
# 3. MODEL TRAINING & EVALUATION
# ===============================
def train_and_evaluate(model, X_tr, y_tr, X_te, y_te, model_name="model"):
    start = time.time()
    model.fit(X_tr, y_tr)
    train_time = time.time() - start

    y_pred = model.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred)
    roc = roc_auc_score(y_te, y_pred)
    print(f"✅ {model_name} | Accuracy={acc:.4f} | F1={f1:.4f} | ROC={roc:.4f} | Time={train_time:.2f}s")

    return {
        "Model": model_name,
        "Accuracy": acc,
        "F1": f1,
        "ROC-AUC": roc,
        "Train Time": train_time,
    }

# ===============================
# 4. FEATURE ENGINEERING
# ===============================
sia = SentimentIntensityAnalyzer()

def extract_custom_features(texts):
    feats = []
    for t in texts:
        score = sia.polarity_scores(t)
        words = t.split()
        feats.append([
            len(t),
            len(words),
            np.mean([len(w) for w in words]) if words else 0,
            t.count("!"),
            sum(1 for c in t if c.isupper()),
            score["compound"],
        ])
    return np.array(feats)

print("\n🧩 Extracting custom numeric features...")
train_feats = extract_custom_features(X_train)
val_feats = extract_custom_features(X_val)
test_feats = extract_custom_features(X_test)

scaler = StandardScaler()
train_feats = scaler.fit_transform(train_feats)
val_feats = scaler.transform(val_feats)
test_feats = scaler.transform(test_feats)

# ===============================
# 5. RUN EXPERIMENTS
# ===============================
results = []

vec, Xtr_vec, Xv_vec, Xte_vec = vectorize_text("tfidf", (1, 2), 5000)
Xtr_comb = hstack([Xtr_vec, train_feats])
Xte_comb = hstack([Xte_vec, test_feats])

models = {
    "MultinomialNB": MultinomialNB(alpha=0.5),
    "BernoulliNB": BernoulliNB(alpha=0.5),
    "LogReg": LogisticRegression(max_iter=300),
    "SVM": LinearSVC(max_iter=2000, C=1.0),
    "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=20),
    "XGBoost": GradientBoostingClassifier(n_estimators=200, learning_rate=0.1),
    "KNN": KNeighborsClassifier(n_neighbors=5),
}

for name, model in models.items():
    # Skip Naive Bayes (cannot handle negative features)
    if "NB" in name:
        print(f"⏭️  Skipping {name} (does not support negative values)")
        continue
    res = train_and_evaluate(model, Xtr_comb, y_train, Xte_comb, y_test, name)
    results.append(res)

# ===============================
# 6. RESULTS & PLOTS
# ===============================
df_results = pd.DataFrame(results).sort_values("Accuracy", ascending=False)
print("\n📊 Final Results:")
print(df_results)

# Plot and save model comparison chart
plt.figure(figsize=(8, 4))
sns.barplot(x="Model", y="Accuracy", data=df_results)
plt.title("Model Comparison (Accuracy)")
plt.xticks(rotation=45)
plt.tight_layout()
acc_chart_path = os.path.join(RESULTS_PATH, "model_comparison_accuracy.png")
plt.savefig(acc_chart_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"✅ Accuracy comparison chart saved to: {acc_chart_path}")

# Confusion matrix for best model
best_model_name = df_results.iloc[0]["Model"]
best_model = models[best_model_name]
y_pred_best = best_model.predict(Xte_comb)
cm = confusion_matrix(y_test, y_pred_best)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
cm_path = os.path.join(RESULTS_PATH, f"confusion_matrix_{best_model_name}.png")
plt.savefig(cm_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"✅ Confusion matrix saved to: {cm_path}")

print(f"\n🏆 Best Model: {best_model_name}")
print(classification_report(y_test, y_pred_best))

print("\n🎯 Assignment 3 pipeline completed successfully.")
