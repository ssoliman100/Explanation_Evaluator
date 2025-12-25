from datasets import load_dataset
import csv
import os

# Climate-FEVER has ONLY a test split
dataset = load_dataset("climate_fever", split="test")

os.makedirs("data", exist_ok=True)
output_path = "data/climate_fever_misinformation.csv"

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
        question = row.get("claim", "")
        short_answer = row.get("label", "")  # SUPPORTS / REFUTES / NEI

        evidence = row.get("evidence", [])
        reasoning_sentences = []

        for ev_set in evidence:
            for ev in ev_set:
                if len(ev) >= 3:
                    reasoning_sentences.append(ev[2])

        reasoning = " ".join(reasoning_sentences)

        writer.writerow([
            question,
            "Medium",
            "NA",
            short_answer,
            reasoning
        ])

print(f"✅ Climate-FEVER saved to {output_path}")
