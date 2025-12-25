import json
import csv
import os

claims_path = "data/claims_train.jsonl"
corpus_path = "data/corpus.jsonl"
output_path = "data/scifact_misinformation.csv"

# Load corpus (abstracts)
corpus = {}
with open(corpus_path, "r", encoding="utf-8") as f:
    for line in f:
        entry = json.loads(line)
        corpus[entry["doc_id"]] = entry["abstract"]

header = ["question", "complexity_level", "math_type", "short_answer", "ground_truth_reasoning"]

os.makedirs("data", exist_ok=True)
with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)

    with open(claims_path, "r", encoding="utf-8") as claims_file:
        for line in claims_file:
            row = json.loads(line)
            question = row.get("claim", "")
            short_answer = row.get("label", "")
            reasoning_sentences = []
            for evidence in row.get("evidence", []):
                # If evidence is a dict, get doc_id and sentences
                if isinstance(evidence, dict):
                    doc_id = evidence.get("doc_id")
                    for sent_idx in evidence.get("sentences", []):
                        abstract = corpus.get(doc_id, [])
                        if 0 <= sent_idx < len(abstract):
                            reasoning_sentences.append(abstract[sent_idx])
                # If evidence is a string (doc_id), just add the whole abstract
                elif isinstance(evidence, str):
                    abstract = corpus.get(evidence, [])
                    reasoning_sentences.extend(abstract)
            reasoning = " ".join(reasoning_sentences)
            writer.writerow([question, "Medium", "NA", short_answer, reasoning])

print(f"✅ SciFact dataset saved to {output_path}")