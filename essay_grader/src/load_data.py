import pandas as pd

def load_dataset():

    df = pd.read_excel("data/sample_essays.xlsx")

    return df