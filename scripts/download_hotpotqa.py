from datasets import load_dataset
import csv
import os

dataset = load_dataset("hotpot_qa", "fullwiki", split="train")

os.makedirs("data", exist_ok=True)
output_path = "data/hotpotqa_misinformation.csv"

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
        short_answer = row.get("answer", "")

        supporting_facts = row.get("supporting_facts", [])
        reasoning_parts = []

        for fact in supporting_facts:
            if isinstance(fact, (list, tuple)) and len(fact) >= 2:
                title = fact[0]
                sent_id = fact[1]
                reasoning_parts.append(f"{title} [sent {sent_id}]")

        reasoning = "; ".join(reasoning_parts)

        writer.writerow([
            question,
            "Medium",
            "NA",
            short_answer,
            reasoning
        ])

print(f"✅ HotpotQA saved to {output_path}")
