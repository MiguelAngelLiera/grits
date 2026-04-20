from src.eval import evaluate_tables

# CSV paths
ground_truth_table = "your_ground_truth_table.csv"
extracted_table = "your_extracted_table.csv"

if __name__ == "__main__":
    evaluate_tables(ground_truth_table, extracted_table)
