import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.transformations import extract_table_from_json


def read_source(path: str) -> Dict[str, np.ndarray]:
    if os.path.isfile(path) and path.endswith(".csv"):
        df = pd.read_csv(path, header=None, dtype=str)
        # df = df.dropna(how="all").dropna(axis=1, how="all")
        if not df.empty:
            return {os.path.basename(path): df.to_numpy(na_value="")}
        return {}

    file_dict = {}
    for file in os.listdir(path):
        if file.endswith(".csv"):
            df = pd.read_csv(os.path.join(path, file), header=None, dtype=str)
            # df = df.dropna(how="all").dropna(axis=1, how="all")
            if not df.empty:
                file_dict[file] = df.to_numpy(na_value="")
    return file_dict


def read_json_source(
    path: str, group_key: Optional[str], column_order: List[str] = None
) -> Dict[str, np.ndarray]:
    file_dict = {}
    if os.path.isfile(path) and path.endswith(".json"):
        if group_key is not None:
            table = extract_table_from_json(
                path, group=group_key, column_order=column_order
            )
            file_dict[os.path.basename(path)] = table
        if group_key is None:
            print(
                "Warning: group_key is not provided for json-json mode. Attempting to read all Tables in the JSON file."
            )
            tables = extract_table_from_json(
                path, group=None, column_order=column_order
            )
            for table_name, table in tables.items():
                file_dict[f"{os.path.basename(path)}_{table_name}"] = table
    else:
        raise ValueError(f"Path {path} is not a valid JSON file.")
    return file_dict


def read_docs(
    original_dir: str,
    extracted_dir: str,
    mode: str,
    *,
    group_key: str = None,
    column_order: List[str] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Reads the original and extracted tables from the specified directories or CSV files."""
    if mode == "json-json" and group_key is not None:
        return read_json_source(
            original_dir, group_key, column_order=column_order
        ), read_json_source(extracted_dir, group_key, column_order=column_order)

    elif mode == "json-json" and group_key is None:
        print(
            "Warning: group_key is not provided for json-json mode. Attempting to read all Tables in the JSON files."
        )
        return read_json_source(
            original_dir, group_key=None, column_order=column_order
        ), read_json_source(extracted_dir, group_key=None, column_order=column_order)

    if mode == "csv-csv":
        return (
            read_source(original_dir),
            read_source(extracted_dir),
        )


def delete_old(folder_path: str):
    """Delete old results of a folder.

    Args:
        folder_path (str): path to folder to clean.
    """
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            os.remove(file_path)
