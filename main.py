import os

import pandas as pd

from src.eval import create_excel, evaluate_tables

# CSV or JSON paths
ground_truth = "/Users/XMK0122/Downloads/datapoints/21 - B2_DataPoints.json"
extracted = "/Users/XMK0122/Downloads/datapoints/21 - B2_DataPoints.json"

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
        group_key="dm_bank_statement",
        column_order=None,
    )

    fscore, precision, recall, accuracy, visualization = results[
        list(results.keys())[0]
    ]
    df = pd.DataFrame(
        data=visualization[1:, :], columns=visualization[0, :]
    )  # 1st row as the column names

    # main_path = os.path.join(os.path.abspath(""),"ie-tables-metric", "output")
    # delete_old(main_path)
    # df.to_csv(os.path.join(main_path, "out.csv"), index=False)
