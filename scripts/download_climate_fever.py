from datasets import load_dataset
import csv, os, math

ds = load_dataset("tdiggelm/climate_fever", split="test")

print(ds.features)  # will show claim_label as ClassLabel(names=['SUPPORTS','REFUTES','NOT_ENOUGH_INFO','DISPUTED'])
print(ds[0]["claim_label"], type(ds[0]["claim_label"]))  # e.g. 0, <class 'int'>

os.makedirs("data_climate_fever_csv", exist_ok=True)

header = [
    "question",
    "complexity_level",
    "math_type",
    "short_answer",
    "ground_truth_reasoning",
]

# Map *integer* label ids to text
ID_TO_TEXT = {
    0: "This claim is supported by the evidence.",
    1: "This claim is refuted by the evidence.",
    2: "There is not enough information in the evidence to verify this claim.",
    3: "The evidence both supports and refutes this claim.",
}

n = len(ds)
chunk_size = 200
num_files = math.ceil(n / chunk_size)

for file_idx in range(num_files):
    start = file_idx * chunk_size
    end = min((file_idx + 1) * chunk_size, n)
    chunk = ds.select(range(start, end))

    out_path = os.path.join(
        "data_climate_fever_csv",
        f"climate_fever_{file_idx+1:03d}.csv"
    )

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for row in chunk:
            question = row["claim"]

            # claim_label is an int id
            label_id = int(row["claim_label"])
            short_answer = ID_TO_TEXT.get(
                label_id,
                f"The label for this claim is {label_id}."
            )

            reasoning_sentences = []
            for ev in row["evidences"]:
                sent = (ev.get("evidence") or "").strip()
                if sent:
                    reasoning_sentences.append(sent)

            reasoning = " | ".join(reasoning_sentences)

            writer.writerow([
                question,
                "Medium",
                "NA",
                short_answer,
                reasoning,
            ])

print("Done.")
