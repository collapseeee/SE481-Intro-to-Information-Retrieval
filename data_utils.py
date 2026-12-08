import pandas as pd
import string

def get_and_clean_data(data_source, data_column):
    data = pd.read_csv(data_source) # 'resource/software_developer_united_states_1971_20191023_1.csv'
    description = data[data_column] # 'job_description'

    # Clean the data by removing punctuation => converting to lowercase => removing extra whitespace => removing duplicate
    cleaned_column = description.apply(lambda s: s.translate(str.maketrans('', '', string.punctuation + u'\xa0')))
    cleaned_column = cleaned_column.apply(lambda s: s.lower())
    cleaned_column = cleaned_column.apply(lambda s: s.translate(str.maketrans(string.whitespace, ' ' * len(string.whitespace), '')))
    cleaned_column = cleaned_column.drop_duplicates()
    return cleaned_column

def simple_tokenize(data_column):
    cleaned_column = data_column.apply(lambda s: [x.strip() for x in s.split()])
    return cleaned_column

def parse_data_column(data_source, data_column):
    cleaned_data = get_and_clean_data(data_source, data_column)
    cleaned_data = simple_tokenize(cleaned_data)
    return cleaned_data