
# import numpy as np
# import pandas as pd
# import re
# from typing import List
# from sklearn.preprocessing import StandardScaler
# from nltk.sentiment.vader import SentimentIntensityAnalyzer
# from collections import Counter

# sia = SentimentIntensityAnalyzer()

import numpy as np
import pandas as pd
import re
from typing import List
from sklearn.preprocessing import StandardScaler
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from collections import Counter
import nltk

# ✅ Ensure VADER lexicon is available
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')

sia = SentimentIntensityAnalyzer()

def extract_basic_stats(texts: List[str]) -> pd.DataFrame:
    res = []
    for t in texts:
        length_chars = len(t)
        words = t.split()
        word_count = len(words)
        avg_word_len = np.mean([len(w) for w in words]) if word_count else 0
        sentence_count = max(1, t.count('.') + t.count('!') + t.count('?'))
        exclamations = t.count('!')
        caps = sum(1 for ch in t if ch.isupper())
        caps_ratio = caps / max(1, length_chars)
        res.append({
            "char_count": length_chars,
            "word_count": word_count,
            "avg_word_len": avg_word_len,
            "sentence_count": sentence_count,
            "exclamation_count": exclamations,
            "caps_ratio": caps_ratio
        })
    return pd.DataFrame(res)

def extract_vader_features(texts: List[str]) -> pd.DataFrame:
    rows = []
    for t in texts:
        v = sia.polarity_scores(t)
        rows.append({"vader_neg": v['neg'], "vader_neu": v['neu'], "vader_pos": v['pos'], "vader_compound": v['compound']})
    return pd.DataFrame(rows)

def count_keyword_presence(texts: List[str], keywords: List[str]) -> pd.DataFrame:
    keys = [k.lower() for k in keywords]
    rows = []
    for t in texts:
        t_low = t.lower()
        row = {f"kw__{k}": (1 if k in t_low else 0) for k in keys}
        rows.append(row)
    return pd.DataFrame(rows)

def build_custom_feature_matrix(texts: List[str], keywords: List[str]=None, scaler: StandardScaler=None):
    df_stats = extract_basic_stats(texts)
    df_vader = extract_vader_features(texts)
    if keywords:
        df_kw = count_keyword_presence(texts, keywords)
        df = pd.concat([df_stats, df_vader, df_kw], axis=1)
    else:
        df = pd.concat([df_stats, df_vader], axis=1)
    if scaler:
        arr = scaler.transform(df)
        return arr
    return df.values
