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



if __name__ == "__main__":
    original_dir = "original_tables"
    extracted_dir = "extracted_tables"
