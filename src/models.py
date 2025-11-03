
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import joblib
import time

def make_pipeline(vectorizer, classifier):
    return Pipeline([
        ('vectorizer', vectorizer),
        ('clf', classifier)
    ])

def train_and_evaluate(pipeline, X_train, y_train, X_val, y_val):
    t0 = time.time()
    pipeline.fit(X_train, y_train)
    train_time = time.time() - t0
    preds = pipeline.predict(X_val)
    acc = accuracy_score(y_val, preds)
    return {"pipeline": pipeline, "train_time": train_time, "val_acc": acc, "preds": preds}

def grid_search_pipeline(pipeline, param_grid, X_train, y_train, cv=5, scoring='f1_macro', n_jobs=-1, use_random=False, n_iter=20):
    if use_random:
        searcher = RandomizedSearchCV(pipeline, param_distributions=param_grid, n_iter=n_iter, cv=cv, scoring=scoring, n_jobs=n_jobs, verbose=2)
    else:
        searcher = GridSearchCV(pipeline, param_grid=param_grid, cv=cv, scoring=scoring, n_jobs=n_jobs, verbose=2)
    searcher.fit(X_train, y_train)
    return searcher

def save_model(model, path):
    joblib.dump(model, path)




