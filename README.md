#  Sentiment Analysis — Text Representation & Machine Learning (Assignment 3)

This project implements a **complete NLP text classification pipeline** using the IMDb dataset.  
It demonstrates how to clean and preprocess text data, engineer custom features, vectorize text, train machine learning models, and compare their performance.

---

##  Objective

To build and evaluate multiple machine learning models for **sentiment classification** using text representation techniques (TF-IDF and custom numeric features).

---

##  Project Structure

```
Text-Representation-Machine-Learning-Classification/
├── data/
│ └── imdb_dataset.csv
| |__ dataset.csv
├── src/
│ ├── main.py
│ ├── feature_engineering.py
│ ├── models.py
│ ├── utils.py
│ └── preprocessing.py
| └── evaluation.py
  |__
└── README.md

```


---

## ⚙️ Setup Instructions

### 1. Create a Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate     # On Windows
# or
source venv/bin/activate  # On macOS/Linux

pip install pandas numpy scikit-learn matplotlib seaborn nltk
```
##  2. Install Dependencies
```
pip install -r requirements.txt
```

## 3. Download Required NLTK Data
import nltk
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("vader_lexicon")

## How to Run the Project
```
 python src/main.py

```
 ### This script will:

 - Load the dataset (imdb_dataset.csv)
 - Clean and preprocess text
 - Extract numeric sentiment features
 - Perform TF-IDF vectorization
 - Train multiple ML models
 - Compare model performance
 - Save accuracy charts and confusion matrices


##  Models Implemented
 | Model                           | Description                                                 |
| ------------------------------- | ----------------------------------------------------------- |
| **Logistic Regression**         | Linear baseline model for classification                    |
| **Linear SVM (LinearSVC)**      | Margin-based linear classifier                              |
| **Random Forest**               | Tree-based ensemble model                                   |
| **Gradient Boosting (XGBoost)** | Boosted ensemble model                                      |
| **K-Nearest Neighbors (KNN)**   | Distance-based classifier                                   |
| **Naive Bayes (Skipped)**       | Skipped because it doesn't handle negative numeric features |


# Feature Engineering

 ## 1. Text Cleaning

 - Lowercasing
- HTML & URL removal
- Stopword removal
- Lemmatization

## 2. Text Representation

 - TF-IDF vectorization with unigram and bigram
 - Maximum 5000 features

## 3. Custom Numeric Features
| Feature             | Description                 |
| ------------------- | --------------------------- |
| `len(text)`         | Total characters            |
| `len(words)`        | Word count                  |
| `avg_word_len`      | Average word length         |
| `exclamation_count` | Count of “!”                |
| `uppercase_count`   | Number of uppercase letters |
| `compound_score`    | Sentiment polarity (VADER)  |


## Output Files
| File                            | Description                                   |
| ------------------------------- | --------------------------------------------- |
| `model_comparison_accuracy.png` | Bar chart comparing model accuracies          |
| `confusion_matrix_<model>.png`  | Confusion matrix of the best-performing model |

## Example Console Output
```
📥 Loading dataset...
✅ Data split: Train=6, Val=2, Test=2
🔠 Vectorization: TFIDF | N-gram (1, 2) | Features=5000
🚀 Training models...
✅ SVM | Accuracy=0.90 | F1=0.89 | ROC=0.91 | Time=2.1s
🎯 Best Model: SVM
✅ Assignment 3 pipeline completed successfully.

```

## Requirements
 - numpy
 - pandas
 - scikit-learn
 - nltk
 - spacy
 - matplotlib
 - seaborn
 - scipy
 - joblib
 - xgboost
 - lightgbm
 - imblearn
 - tqdm
 - yellowbrick
 - tensorflow
 - pytest


## Output Files
| File                            | Description                                   |
| ------------------------------- | --------------------------------------------- |
| `model_comparison_accuracy.png` | Bar chart comparing model accuracies          |
| `confusion_matrix_<model>.png`  | Confusion matrix of the best-performing model |
