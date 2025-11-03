from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import numpy as np
import scipy.sparse as sp

def build_count_vectorizer(max_features=None, min_df=2, max_df=1.0, binary=False, ngram_range=(1,1), analyzer="word"):
    return CountVectorizer(
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        binary=binary,
        ngram_range=ngram_range,
        analyzer=analyzer
    )

def build_tfidf_vectorizer(max_features=None, min_df=2, max_df=1.0, norm='l2', use_idf=True, smooth_idf=True, sublinear_tf=False, ngram_range=(1,1), analyzer='word'):
    return TfidfVectorizer(
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        norm=norm,
        use_idf=use_idf,
        smooth_idf=smooth_idf,
        sublinear_tf=sublinear_tf,
        ngram_range=ngram_range,
        analyzer=analyzer
    )

def analyze_vocab_and_sparsity(matrix):
    n_docs, n_features = matrix.shape
    nnz = matrix.nnz
    sparsity = 1.0 - (nnz / (n_docs * n_features))
    return {"n_docs": n_docs, "n_features": n_features, "nnz": nnz, "sparsity": sparsity}

def top_features_from_vectorizer(vectorizer, n=20, tfidf_matrix=None, by_idf=False):
    feature_names = vectorizer.get_feature_names_out()
    if by_idf and hasattr(vectorizer, 'idf_'):
        scores = vectorizer.idf_
        idx = np.argsort(scores)[::-1][:n]
        return [(feature_names[i], float(scores[i])) for i in idx]

    if tfidf_matrix is not None:
        mean_scores = np.array(tfidf_matrix.mean(axis=0)).ravel()
        idx = np.argsort(mean_scores)[::-1][:n]
        return [(feature_names[i], float(mean_scores[i])) for i in idx]

    return []
