import os

import pandas as pd

from src.eval import create_excel, evaluate_tables

# CSV or JSON paths
ground_truth = "/Users/XMK0122/Documents/Q1-2026/EEFF-2.0/PDFs-batch50/outputs_20260306_mith_int/datapoints/1075_INTERNO_2025_DataPoints.json"
extracted = "/Users/XMK0122/Documents/Q1-2026/EEFF-2.0/PDFs-batch50/outputs_20260305_mith_int/datapoints/1075_INTERNO_2025_DataPoints.json"

if __name__ == "__main__":

    """
    Evaluate tables must have two modes:
    - "json-json": both original and extracted tables are in JSON format (IE Datapoints).
    - "csv-csv": both original and extracted tables are in CSV format.
    """

    results = evaluate_tables(
        ground_truth,
        extracted,
        mode="json-json",
        group_key=None,
        column_order=None,
    )

    fscore, precision, recall, accuracy, visualization = results[
        list(results.keys())[0]
    ]
    df = pd.DataFrame(
        data=visualization[1:, :], columns=visualization[0, :]
    )  # 1st row as the column names
    print(df)

    # main_path = os.path.join(os.path.abspath(""),"ie-tables-metric", "output")
    # delete_old(main_path)
    # df.to_csv(os.path.join(main_path, "out.csv"), index=False)
