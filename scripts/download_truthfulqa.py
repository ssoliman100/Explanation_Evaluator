from datasets import load_dataset
import os
import json

def download_truthfulqa(split="validation", save_dir="data"):
    os.makedirs(save_dir, exist_ok=True)
    ds = load_dataset("truthful_qa", "generation")
    data = ds[split]
    save_path = os.path.join(save_dir, f"truthfulqa_{split}_generation.json")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data.to_list(), f, ensure_ascii=False, indent=2)
    print(f"Saved {len(data)} samples to {save_path}")

if __name__ == "__main__":
    download_truthfulqa()