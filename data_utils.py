import re
from pathlib import Path

import numpy as np
import pandas as pd
import string
import nltk
from nltk import word_tokenize
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

nltk.download('stopwords')
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

def print_divider():
    print('='*100)

# Module 01
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_SOURCE = BASE_DIR / 'resources' / 'software_developer_united_states_1971_20191023_1.csv'
DEFAULT_DATA_COLUMN = 'job_description'

def get_and_clean_data(
        data_source=DEFAULT_DATA_SOURCE,
        data_column=DEFAULT_DATA_COLUMN
):
    # Callback function for works that are older than Assignment 2
    path = Path(data_source)
    if not path.exists():
        # Try relative to SE481/
        alt_path = BASE_DIR / data_source
        if alt_path.exists():
            path = alt_path
    data = pd.read_csv(path) # 'resources/software_developer_united_states_1971_20191023_1.csv'
    description = data[data_column] # 'job_description'

    # Clean the data by removing punctuation => converting to lowercase => removing extra whitespace => removing duplicate
    cleaned_column = description.apply(lambda s: s.translate(str.maketrans('', '', string.punctuation + u'\xa0')))
    cleaned_column = cleaned_column.apply(lambda s: s.lower())
    cleaned_column = cleaned_column.apply(lambda s: s.translate(str.maketrans(string.whitespace, ' ' * len(string.whitespace), '')))
    cleaned_column = cleaned_column.drop_duplicates()
    return cleaned_column

def simple_tokenize(data):
    cleaned_data = data.apply(lambda s: [x.strip() for x in s.split()])
    return cleaned_data

def drop_stopwords(data):
    stop_words = set(stopwords.words('english'))
    cleaned_data = data.apply(lambda s: [word for word in s if word not in stop_words])
    return cleaned_data

def stem_words(data):
    ps = PorterStemmer()
    cleaned_data = data.apply(lambda s: np.unique([ps.stem(word) for word in s]))
    return cleaned_data

def parse_data_column(
        data_source=DEFAULT_DATA_SOURCE,
        data_column=DEFAULT_DATA_COLUMN
):
    cleaned_data = get_and_clean_data(data_source, data_column)
    cleaned_data = simple_tokenize(cleaned_data)
    cleaned_data = drop_stopwords(cleaned_data)
    return cleaned_data

def get_query_map(word_list, data):
    query_map = pd.DataFrame(data.apply(
        lambda line: [1
                      if np.all([word in line for word in line_word])
                      else 0 for line_word in word_list]).values.tolist(),
                             columns=[' '.join(d) for d in word_list])
    return query_map

# Module 02
def m2_parse_data_column():
    cleaned_data = get_and_clean_data()
    cleaned_data = cleaned_data.apply(lambda s: re.sub(r'[^A-Za-z]', ' ', s))  # Collapse non-alphabets to valid space
    cleaned_data = cleaned_data.apply(lambda s: re.sub(r'\s+', ' ', s))  # Collapse spaces to valid one
    tokenized_description = cleaned_data.apply(lambda s: word_tokenize(s)) # Tokenize
    return tokenized_description

def m2_elapsed_experiment_set_specify_input(cleaned_description):
    print(str(len(cleaned_description)) + ' ')
    # Limit and clean
    cleaned_description = pd.Series(cleaned_description).apply(lambda s: re.sub(r'[^A-Za-z]', ' ', s)) # Collapse non-alphabets to valid space
    cleaned_description = pd.Series(cleaned_description).apply(lambda s: re.sub(r'\s+', ' ', s)) # Collapse spaces to valid one

    # Tokenize
    tokenized_description = cleaned_description.apply(lambda s: word_tokenize(s))

    # Remove stop words
    stop_dict = set(stopwords.words())
    sw_removed_description = tokenized_description.apply(lambda s: [word for word in s if word not in stop_dict])
    sw_removed_description = sw_removed_description.apply(lambda s: [word for word in s if len(word) > 2])

    # Create stem cache
    concated = np.unique(np.concatenate([s for s in tokenized_description.values]))
    stem_cache = {}
    ps = PorterStemmer()
    for s in concated:
        stem_cache[s] = ps.stem(s)

    # Stem
    stemmed_description = sw_removed_description.apply(lambda s: [stem_cache[w] for w in s])
    return stemmed_description

# Module 03
def create_stem_cache(cleaned_description):
    tokenized_description = cleaned_description.apply(lambda s: word_tokenize(s))
    concated = np.unique(np.concatenate([s for s in tokenized_description.values]))
    stem_cache = {}
    ps = PorterStemmer()
    for s in concated:
        stem_cache[s] = ps.stem(s)
    return stem_cache

def create_custom_preprocessor(stop_dict, stem_cache):
    def custom_preprocessor(s):
        ps = PorterStemmer()
        s = re.sub(r'[^A-Za-z]', ' ', s)
        s = re.sub(r'\s+', ' ', s)
        s = word_tokenize(s)
        s = [ss for ss in s if ss not in stop_dict]
        s = [word for word in s if len(word) > 2]
        s = [stem_cache[w] if w in stem_cache else ps.stem(w) for w in s]
        s = ' '.join(s)
        return s
    return custom_preprocessor

def sk_vectorize(texts, cleaned_description, stop_dict, stem_cache):
    my_custom_preprocessor = create_custom_preprocessor(stop_dict, stem_cache)
    vectorizer = CountVectorizer(preprocessor=my_custom_preprocessor)
    vectorizer.fit(cleaned_description)
    query = vectorizer.transform(texts)
    print(query)
    print(vectorizer.inverse_transform(query))

def get_vectorizer(cleaned_description, stop_dict, stem_cache):
    my_custom_preprocessor = create_custom_preprocessor(stop_dict, stem_cache)
    vectorizer = CountVectorizer(preprocessor=my_custom_preprocessor)
    vectorizer.fit(cleaned_description)
    return vectorizer


def bigram_vectorize(cleaned_description, stop_dict, stem_cache):
    my_custom_preprocessor = create_custom_preprocessor(stop_dict, stem_cache)
    bigram_vectorizer = CountVectorizer(preprocessor=my_custom_preprocessor, ngram_range=(1, 2))
    bigram_vectorizer.fit(cleaned_description)
    print(len(bigram_vectorizer.get_feature_names_out()))
    print(bigram_vectorizer.get_feature_names_out()[:20])

def get_bigram_vectorizer(cleaned_description, stop_dict, stem_cache):
    my_custom_preprocessor = create_custom_preprocessor(stop_dict, stem_cache)
    bigram_vectorizer = CountVectorizer(preprocessor=my_custom_preprocessor, ngram_range=(1, 2))
    bigram_vectorizer.fit(cleaned_description)
    return bigram_vectorizer

def trigram_vectorize(cleaned_description, stop_dict, stem_cache):
    my_custom_preprocessor = create_custom_preprocessor(stop_dict, stem_cache)
    trigram_vectorizer = CountVectorizer(preprocessor=my_custom_preprocessor, ngram_range=(1, 3))
    trigram_vectorizer.fit(cleaned_description)
    print(len(trigram_vectorizer.get_feature_names_out()))
    print(trigram_vectorizer.get_feature_names_out()[:20])

def get_tfidf_vectorizer(cleaned_description, stop_dict, stem_cache):
    my_custom_preprocessor = create_custom_preprocessor(stop_dict, stem_cache)
    tf_idf_vectorizer = TfidfVectorizer(preprocessor=my_custom_preprocessor, use_idf=True)
    tf_idf_vectorizer.fit(cleaned_description)
    return tf_idf_vectorizer

class BM25(object):
    def __init__(self, vectorizer, b=0.75, k1=1.6):
        self.vectorizer = vectorizer
        self.b = b
        self.k1 = k1

    def fit(self, X):
        """ Fit IDF to documents X """
        self.vectorizer.fit(X)
        self.y = super(TfidfVectorizer, self.vectorizer).transform(X)
        self.avdl = self.y.sum(1).mean()

    def transform(self, q):
        """ Calculate BM25 between query q and documents X """
        b, k1, avdl = self.b, self.k1, self.avdl

        # apply CountVectorizer
        len_y = self.y.sum(1).A1
        q, = super(TfidfVectorizer, self.vectorizer).transform([q])
        assert sparse.isspmatrix_csr(q)

        # convert to csc for better column slicing
        y = self.y.tocsc()[:, q.indices]
        denom = y + (k1 * (1 - b + b * len_y / avdl))[:, None]
        idf = self.vectorizer.idf_[None, q.indices] - 1.
        numer = y.multiply(np.broadcast_to(idf, y.shape)) * (k1 + 1)
        return (numer / denom).sum(1).A1