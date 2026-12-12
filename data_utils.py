import numpy as np
import pandas as pd
import string
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

def get_and_clean_data(data_source, data_column):
    data = pd.read_csv(data_source) # 'resource/software_developer_united_states_1971_20191023_1.csv'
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

# Stem the word before do a comparison with parsed data.
def parse_data_column(data_source, data_column):
    cleaned_data = get_and_clean_data(data_source, data_column)
    cleaned_data = simple_tokenize(cleaned_data)
    cleaned_data = drop_stopwords(cleaned_data)
    # cleaned_data = stem_words(cleaned_data) # skip stemming for this assignment
    return cleaned_data

def get_query_map(word_list, data):
    ps = PorterStemmer()
    stemmed_word_list = word_list
    stemmed_word_list = stemmed_word_list.apply(lambda s: np.unique([ps.stem(word) for word in s]))

    query_map = pd.DataFrame(data.apply(
        lambda line: [1
                      if np.all([word in line for word in line_word])
                      else 0 for line_word in word_list]).values.tolist(),
                             columns=[' '.join(d) for d in stemmed_word_list])
    return query_map