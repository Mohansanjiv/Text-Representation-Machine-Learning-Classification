import pandas as pd
from sklearn.preprocessing import StandardScaler
from feature_engineering import (
    build_custom_feature_matrix,
    extract_basic_stats,
    extract_vader_features,
    count_keyword_presence
)

if __name__ == "__main__":
    texts = [
        "I love this product! It's absolutely amazing!",
        "This is terrible... I hate it so much.",
        "It's okay, not too bad, not too good.",
        "WOW!!! Best experience ever!!!",
        "meh, it's fine I guess."
    ]

    keywords = ["love", "hate", "amazing", "terrible", "wow"]

    # Test without scaling
    print("=== Without Scaler ===")
    features = build_custom_feature_matrix(texts, keywords)
    print(pd.DataFrame(features, columns=[
        *extract_basic_stats(texts).columns,
        *extract_vader_features(texts).columns,
        *count_keyword_presence(texts, keywords).columns
    ]))

    # Test with scaling
    print("\n=== With StandardScaler ===")
    scaler = StandardScaler()
    df_features = pd.DataFrame(build_custom_feature_matrix(texts, keywords))
    scaler.fit(df_features)
    scaled = build_custom_feature_matrix(texts, keywords, scaler=scaler)
    print(scaled)
