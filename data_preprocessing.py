import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# Dataset path
DATA_PATH = "data/car_data.csv"


# 1. Load and clean dataset
def load_dataset():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "Brand",
        "Model",
        "Year",
        "Selling_Price",
        "KM_Driven",
        "Fuel",
        "Seller_Type",
        "Transmission",
        "Owner"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Required column missing: {column}"
            )

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Convert target column to numeric
    df["Selling_Price"] = pd.to_numeric(
        df["Selling_Price"],
        errors="coerce"
    )

    # Remove rows where target is missing
    df = df.dropna(subset=["Selling_Price"])

    # Remove invalid negative prices
    df = df[df["Selling_Price"] >= 0]

    return df


# 2. Separate features and target
def prepare_data():

    df = load_dataset()

    X = df.drop("Selling_Price", axis=1)
    y = df["Selling_Price"]

    # Split dataset into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    return X_train, X_test, y_train, y_test


# 3. Create preprocessing pipeline
def build_preprocessor(X_train):

    numerical_features = X_train.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    # Numerical data preprocessing
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical data preprocessing
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine both pipelines
    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    return preprocessor


# Run this file directly to check preprocessing
if __name__ == "__main__":

    X_train, X_test, y_train, y_test = prepare_data()

    print("Data preprocessing completed successfully!")
    print("Training data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)
    print("Training target shape:", y_train.shape)
    print("Testing target shape:", y_test.shape)