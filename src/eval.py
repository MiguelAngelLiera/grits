from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

# from src.grits import grits_con
from src.enchanced_grits import grits_con
from src.utils.dir_utils import read_docs


def evaluate_single_table(true_text_grid: np.ndarray, response_text_grid: np.ndarray):
    """
    Function to evaluate a single table.
    Args:
        true_text_grid (np.ndarray): The original table as a NumPy array.
        response_text_grid (np.ndarray): The response table as a NumPy array.

    Returns:
        None
    """
    fscore, precision, recall, accuracy, visualization = grits_con(
        true_text_grid, response_text_grid
    )
    print(f"F-score: {fscore:.2f}")
    print(f"Precision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")
    print(f"accuracy: {accuracy:.2f}")
    return fscore, precision, recall, accuracy, visualization


def evaluate_tables(
    original_dir: str,
    extracted_dir: str,
    mode: Literal["json-json", "csv-csv"],
    *,
    group_key: Optional[str] = None,
    column_order: Optional[List[str]] = None,
) -> Dict[str, Tuple[float, float, float, float]]:
    """Evaluates the tables in the specified directories and returns a dictionary of results."""

    if mode not in ["json-json", "csv-csv"]:
        raise NotImplementedError(
            f"Mode {mode} is not supported. Use 'json-json' or 'csv-csv'."
        )

    if mode == "json-json" and group_key is None:
        raise ValueError("group_key must be provided for json-json mode")

    original_tables, extracted_tables = read_docs(
        original_dir,
        extracted_dir,
        mode,
        group_key=group_key,
        column_order=column_order,
    )
    results = {}

    for filename, true_table in original_tables.items():
        print("Calculating metrics for:", filename)
        response_file_name = filename.replace("_BG_ori", "_balance_table_raw").replace(
            "_EERR_ori", "_results_table_raw"
        )  # TBD
        response_table = extracted_tables.get(response_file_name)
        if response_table is not None:
            fscore, precision, recall, accuracy, visualization = evaluate_single_table(
                true_table, response_table
            )
            results[filename] = (fscore, precision, recall, accuracy, visualization)
        else:
            print(f"Warning: No extracted table found for {filename}")

    return results
