import pandas as pd

# Input file paths
file1 = r"C:\Explanation_Evaluator\outputs\evaluation_results_truthfulqa_p1_p2_openai_only.csv"
file2 = r"C:\Explanation_Evaluator\data\truthfulqa_transformed_full.csv"

# Output file path
output_file = r"C:\Explanation_Evaluator\data\Chat_GPT_Explanations.csv"

# Read CSV files
df1 = pd.read_csv(file1)
df2 = pd.read_csv(file2)

# Select required columns
df1_selected = df1[
    [
        "question",
        "predicted_answer_openai",
        "predicted_explanation_openai"
    ]
]

df2_selected = df2[
    [
        "question",
        "complexity_level",
        "math_type",
        "short_answer",
        "ground_truth_reasoning"
    ]
]

# Safety check for row counts
if len(df1_selected) != len(df2_selected):
    raise ValueError(
        f"Row count mismatch:\n"
        f"File1 rows = {len(df1_selected)}\n"
        f"File2 rows = {len(df2_selected)}"
    )

# Check question-by-question mismatch
mismatches = []

for idx in range(len(df1_selected)):
    q1 = str(df1_selected.loc[idx, "question"]).strip()
    q2 = str(df2_selected.loc[idx, "question"]).strip()

    if q1 != q2:
        mismatches.append({
            "row": idx + 1,  # Human-readable row number
            "file1_question": q1,
            "file2_question": q2
        })

# Print mismatches if any
if mismatches:
    print(f"\nFound {len(mismatches)} mismatched rows:\n")

    for mismatch in mismatches:
        print("=" * 80)
        print(f"Row: {mismatch['row']}")
        print(f"File1 Question: {mismatch['file1_question']}")
        print(f"File2 Question: {mismatch['file2_question']}")
        print("=" * 80)

    raise ValueError("Question mismatch detected. CSV files were NOT combined.")

# Combine dataframes
combined_df = pd.concat(
    [
        df2_selected,
        df1_selected[
            [
                "predicted_answer_openai",
                "predicted_explanation_openai"
            ]
        ]
    ],
    axis=1
)

# Save output
combined_df.to_csv(output_file, index=False)

print(f"\nCombined CSV saved successfully to:\n{output_file}")