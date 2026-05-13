import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd

#from src.grits import grits_con
from src.enchanced_grits import grits_con
from src.utils.dir_utils import delete_old
import datetime


def read_docs(
    original_dir: str, extracted_dir: str
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Reads the original and extracted tables from the specified directories or CSV files."""

    def read_source(path: str) -> Dict[str, pd.DataFrame]:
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

    return (
        read_source(original_dir),
        read_source(extracted_dir),
    )


def evaluate_single_table(true_text_grid: np.ndarray, response_text_grid: np.ndarray):
    """
    Function to evaluate a single table.
    Args:
        true_text_grid (np.ndarray): The original table as a NumPy array.
        response_text_grid (np.ndarray): The response table as a NumPy array.

    Returns:
        None
    """
    fscore, precision, recall, accuracy, visualization, warnings = grits_con(
        true_text_grid, response_text_grid
    )
    print(f"F-score: {fscore:.2f}")
    print(f"Precision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")
    print(f"accuracy: {accuracy:.2f}")
    for w in warnings:
        print(w)
    return fscore, precision, recall, accuracy, visualization, warnings


def create_excel(output_path = "output", _delete_old = True):
    def decorator(function):
        def wrapper(*args, **kwargs):
            output_path_ = kwargs.pop('output_path', output_path)
            _delete_old_ = kwargs.pop('_delete_old', _delete_old)

            abs_path_ = os.path.abspath("")
            
            out_path = os.path.join(abs_path_,output_path_)

            if not os.path.exists(out_path):
                os.makedirs(out_path)

            if _delete_old_:
                delete_old(out_path)
            
            _date = datetime.datetime.now()
            excel_path = os.path.join(out_path, f"tables_{_date}.xlsx")
            results = function(*args, **kwargs)

            final_acc = {"document": [], "metric": []}
            with pd.ExcelWriter(excel_path, engine="xlsxwriter") as writer:
                for filename, metrics in results.items():
                    visualization = metrics[4]
                    
                    visualization = pd.DataFrame(data=visualization[:,:])  # 1st row as the column names
                    visualization.to_excel(writer, sheet_name=filename, index=False, header=False)
            
                final_acc["document"] = final_acc["document"] + list(results.keys()) + ["total"]
                metrics = [v[3] for v in results.values()]
                final_acc["metric"] = final_acc["metric"] + metrics + [sum(metrics) / len(metrics)]
                final_acc = pd.DataFrame(final_acc)
                final_acc.to_excel(writer, sheet_name="total", index=False)

            return results
        return wrapper
    return decorator

@create_excel()
def evaluate_tables(
    original_dir: str, extracted_dir: str
) -> Dict[str, Tuple[float, float, float, float]]:
    """Evaluates the tables in the specified directories and returns a dictionary of results."""
    original_tables, extracted_tables = read_docs(original_dir, extracted_dir)
    results = {}
    file_warnings = {}

    for filename, true_table in original_tables.items():
        print("Calculating metrics for:", filename)
        response_file_name = filename.replace("_BG_ori", "_balance_table_raw").replace(
            "_EERR_ori", "_results_table_raw"
        )  # TBD
        response_table = extracted_tables.get(response_file_name)
        if response_table is not None:
            fscore, precision, recall, accuracy, visualization, warnings = evaluate_single_table(
                true_table, response_table
            )
            results[filename] = (fscore, precision, recall, accuracy, visualization)
            file_warnings[filename] = warnings
        else:
            print(f"Warning: No extracted table found for {filename}")

    return results

