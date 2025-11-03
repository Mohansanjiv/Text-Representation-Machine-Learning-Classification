# src/test_models.py
import os
import joblib
from tempfile import TemporaryDirectory
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
import models


def test_make_pipeline():
    print("Testing: make_pipeline() ...")
    vectorizer = CountVectorizer()
    classifier = LogisticRegression()
    pipeline = models.make_pipeline(vectorizer, classifier)

    assert "vectorizer" in pipeline.named_steps, "Vectorizer missing in pipeline"
    assert "clf" in pipeline.named_steps, "Classifier missing in pipeline"
    print("✅ make_pipeline() passed.")


def test_train_and_evaluate():
    print("Testing: train_and_evaluate() ...")
    X_train = ["good movie", "bad film", "great acting", "terrible plot"]
    y_train = [1, 0, 1, 0]
    X_val = ["amazing film", "horrible movie"]
    y_val = [1, 0]

    pipeline = models.make_pipeline(CountVectorizer(), LogisticRegression(max_iter=100))
    result = models.train_and_evaluate(pipeline, X_train, y_train, X_val, y_val)

    assert "val_acc" in result, "Validation accuracy missing"
    assert 0 <= result["val_acc"] <= 1, "Validation accuracy out of range"
    print(f"✅ train_and_evaluate() passed. Accuracy = {result['val_acc']:.2f}")


def test_grid_search_pipeline():
    print("Testing: grid_search_pipeline() ...")
    X_train = ["good movie", "bad film", "great acting", "terrible plot"]
    y_train = [1, 0, 1, 0]

    vectorizer = CountVectorizer()
    clf = LogisticRegression(max_iter=100)
    pipeline = models.make_pipeline(vectorizer, clf)

    param_grid = {"clf__C": [0.1, 1, 10]}
    search = models.grid_search_pipeline(
        pipeline, param_grid, X_train, y_train, cv=2, n_jobs=1
    )

    assert hasattr(search, "best_estimator_"), "Grid search failed"
    print("✅ grid_search_pipeline() passed.")


def test_save_and_load_model():
    print("Testing: save_model() ...")
    X_train = ["good movie", "bad film"]
    y_train = [1, 0]

    pipeline = models.make_pipeline(CountVectorizer(), LogisticRegression(max_iter=100))
    pipeline.fit(X_train, y_train)

    with TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "test_model.joblib")
        models.save_model(pipeline, path)

        assert os.path.exists(path), "Model file not saved"
        loaded = joblib.load(path)
        preds = loaded.predict(["good movie", "bad film"])
        assert len(preds) == 2, "Loaded model not working properly"

    print("✅ save_model() passed.")


if __name__ == "__main__":
    print("\n🔍 Running all model tests...\n")
    test_make_pipeline()
    test_train_and_evaluate()
    test_grid_search_pipeline()
    test_save_and_load_model()
    print("\n🎉 All tests completed successfully!")
