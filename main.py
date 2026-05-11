from src.eval import evaluate_tables
from src.utils.dir_utils import delete_old
import pandas as pd
import os

# CSV paths
ground_truth_table = "/Users/XMK0406/Developer/repos/IE/pe-ea-00110_edos_cta/eecc_metrics/movimientos/Tablas originales_SANTANDER_25/test/21 - B2.csv"
extracted_table = "/Users/XMK0406/Developer/repos/IE/pe-ea-00110_edos_cta/eecc_metrics/movimientos/extracciones/INNER/SANTANDER_25/21 - B2.csv"

if __name__ == "__main__":
    results = evaluate_tables(ground_truth_table, extracted_table)
    
    fscore, precision, recall, accuracy, visualization = results[list(results.keys())[0]]
    df = pd.DataFrame(data=visualization[1:,:],
                columns=visualization[0,:])  # 1st row as the column names

    
    main_path = os.path.join(os.path.abspath(""),"ie-tables-metric", "output")
    delete_old(main_path)
    df.to_csv(os.path.join(main_path, "out.csv"), index=False)
