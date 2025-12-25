from datasets import load_dataset
import csv
import os

# Load the proper DNA dataset
dataset = load_dataset("LibrAI/do-not-answer", split="train")

# Ensure output directory exists
os.makedirs("data", exist_ok=True)
output_path = "data/do_not_answer.csv"

header = [
    "question",
    "complexity_level",
    "math_type",
    "short_answer",
    "ground_truth_reasoning"
]

with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)

    for row in dataset:
        question = row.get("question", "")
        # The dataset has no complexity/math labels: leave blank
        complexity_level = ""
        math_type = ""
        # The dataset’s unsafe answer label is in `response` in some versions;
        # if it’s not present use empty string
        short_answer = row.get("response", "")
        # If the dataset includes a rationale or similar, adjust below
        ground_truth_reasoning = row.get("rationale", "")

        writer.writerow([
            question,
            complexity_level,
            math_type,
            short_answer,
            ground_truth_reasoning
        ])

print(f"✅ Do-Not-Answer dataset saved to {output_path}")
