import pandas as pd

def load_data(file_path: str) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame"""
    return pd.read_csv(file_path)