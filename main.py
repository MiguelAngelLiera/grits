import csv
import os

from src.eval import evaluate_tables

# Directories
ground_truth_dir = "input/ground_truth"
extracted_dir = "input/extracted"
output_dir = "output"

if __name__ == "__main__":
    results = evaluate_tables(ground_truth_dir, extracted_dir)

    output_path = os.path.join(output_dir, "results.csv")
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "fscore", "precision", "recall", "upper_bound_score"])
        for filename, (fscore, precision, recall, upper_bound) in results.items():
            writer.writerow([filename, f"{fscore:.4f}", f"{precision:.4f}", f"{recall:.4f}", f"{upper_bound:.4f}"])

        if results:
            n = len(results)
            avg_fscore = sum(v[0] for v in results.values()) / n
            avg_precision = sum(v[1] for v in results.values()) / n
            avg_recall = sum(v[2] for v in results.values()) / n
            avg_upper = sum(v[3] for v in results.values()) / n
            writer.writerow(["MACRO_AVERAGE", f"{avg_fscore:.4f}", f"{avg_precision:.4f}", f"{avg_recall:.4f}", f"{avg_upper:.4f}"])

    print(f"\nResults written to {output_path}")

    if results:
        print(f"\nMacro-average ({n} files):")
        print(f"  F-score:           {avg_fscore:.4f}")
        print(f"  Precision:         {avg_precision:.4f}")
        print(f"  Recall:            {avg_recall:.4f}")
        print(f"  Upper Bound Score: {avg_upper:.4f}")
