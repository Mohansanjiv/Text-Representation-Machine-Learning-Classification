from vectorization import (
    build_count_vectorizer,
    build_tfidf_vectorizer,
    analyze_vocab_and_sparsity,
    top_features_from_vectorizer
)
import numpy as np

docs = [
    "I love this movie, it was fantastic!",
    "This movie was terrible and boring.",
    "Absolutely wonderful experience, I loved it!",
    "Worst film I have ever seen.",
    "The movie was okay, not great but not bad either."
]

print("=== COUNT VECTORIZER ===")
count_vec = build_count_vectorizer(max_features=20, min_df=1, ngram_range=(1, 2))
count_matrix = count_vec.fit_transform(docs)

print("Feature names (Count):")
print(count_vec.get_feature_names_out())
print("Matrix shape:", count_matrix.shape)
print("Sparsity info:", analyze_vocab_and_sparsity(count_matrix))

print("\n=== TF-IDF VECTORIZER ===")
tfidf_vec = build_tfidf_vectorizer(max_features=20, min_df=1, ngram_range=(1, 2))
tfidf_matrix = tfidf_vec.fit_transform(docs)

print("Feature names (TF-IDF):")
print(tfidf_vec.get_feature_names_out())
print("Matrix shape:", tfidf_matrix.shape)
print("Sparsity info:", analyze_vocab_and_sparsity(tfidf_matrix))

print("\n=== TOP FEATURES (by IDF) ===")
top_idf = top_features_from_vectorizer(tfidf_vec, n=10, by_idf=True)
for feature, score in top_idf:
    print(f"{feature:<20} {score:.3f}")

print("\n=== TOP FEATURES (by TF-IDF mean score) ===")
top_tfidf = top_features_from_vectorizer(tfidf_vec, n=10, tfidf_matrix=tfidf_matrix)
for feature, score in top_tfidf:
    print(f"{feature:<20} {score:.3f}")
