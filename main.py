import os
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

def read_docs(
        original_dir: str,
        extracted_dir: str
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Reads the original and extracted tables from the specified directories."""

    def read_directory(path: str) -> Dict[str, pd.DataFrame]:
        file_dict = {}
        for file in os.listdir(path):
            if file.endswith(".csv"):
                df = pd.read_csv(os.path.join(path, file), header=None, dtype=str)
                df = df.dropna(how="all").dropna(axis=1, how="all")
                if not df.empty:
                    file_dict[file] = df
        return file_dict

    return (
        read_directory(original_dir),
        read_directory(extracted_dir),
    )

def fuzzy_match(
        original_df: pd.DataFrame,
        response_df: pd.DataFrame,
        row_threshold: int = 80
):
    """
    Function for fuzzy matching between original and response tables.
    Args:
        original_df (pd.DataFrame): The original table as a DataFrame.
        response_df (pd.DataFrame): The response table as a DataFrame.
        row_threshold (int): The threshold for considering a row valid
    
    Returns:
        None
    """
    # TBD: Implement the fuzzy matching logic here
    pass


def evaluate_single_table(
        original_df: pd.DataFrame,
        response_df: pd.DataFrame,
        row_threshold: int = 80
):
    """
    Function to evaluate a single table.
    Args:
        original_df (pd.DataFrame): The original table as a DataFrame.
        response_df (pd.DataFrame): The response table as a DataFrame.
        row_threshold (int): The threshold for considering a row valid
    
    Returns:
        None
    """
    # TBD: Implement the evaluation logic here
    pass

if __name__ == "__main__":
    original_dir = "original_tables"
    extracted_dir = "extracted_tables"
