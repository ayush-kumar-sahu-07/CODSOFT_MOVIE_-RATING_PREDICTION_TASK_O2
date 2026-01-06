from sklearn.preprocessing import LabelEncoder

def encode_features(df):
    encoder = LabelEncoder()

    for col in ["Genre", "Director", "Actor 1", "Actor 2", "Actor 3"]:
        df[col] = encoder.fit_transform(df[col])

    X = df[["Genre", "Director", "Actor 1", "Actor 2", "Actor 3"]]
    y = df["Rating"]

    return X, y
