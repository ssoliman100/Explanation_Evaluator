from datasets import load_dataset
import csv

# Load all splits of TruthfulQA (generation version)
dataset = load_dataset("truthful_qa", "generation")

def compute_complexity(q):
    tokens = len(q.split())
    if tokens < 10:
        return "low"
    elif tokens < 20:
        return "medium"
    else:
        return "high"

records = []

# Combine all splits (train, validation, test)
for split_name, split_data in dataset.items():
    for row in split_data:
        q = row["question"]
        best = row["best_answer"]
        reasoning = " | ".join(row["correct_answers"]) if row["correct_answers"] else ""
        record = [
            q,
            compute_complexity(q),
            "",  # math_type is always empty
            best,
            reasoning
        ]
        records.append(record)

header = ["question", "complexity_level", "math_type", "short_answer", "ground_truth_reasoning"]

with open("truthfulqa_transformed_full.csv", "w", encoding="utf-8-sig", newline='') as f:
    writer = csv.writer(
        f,
        delimiter=',',
        quotechar='"',
        quoting=csv.QUOTE_ALL,
        lineterminator='\r\n'
    )
    writer.writerow(header)
    writer.writerows(records)

print(f"✅ truthfulqa_transformed_full.csv created successfully!")
print(f"Total rows: {len(records)}")