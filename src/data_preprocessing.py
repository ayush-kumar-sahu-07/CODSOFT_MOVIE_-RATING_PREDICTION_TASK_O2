import pandas as pd

def load_and_clean_data(path):
    df = pd.read_csv(path, encoding="latin1")

    # Remove missing ratings
    df = df.dropna(subset=["Rating"])

    # Fill missing categorical values
    categorical_cols = ["Genre", "Director", "Actor 1", "Actor 2", "Actor 3"]
    for col in categorical_cols:
        df[col] = df[col].fillna("Unknown")

    return df
