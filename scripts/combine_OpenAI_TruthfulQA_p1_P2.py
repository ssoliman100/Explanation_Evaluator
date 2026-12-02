import pandas as pd

# Input file paths
file1 = "outputs/evaluation_results_20251014_175331.csv"
file2 = "outputs/evaluation_results_20251027_185405.csv"
output_file = "outputs/evaluation_results_truthfulqa_p1_p2_openai_only.csv"

# List of OpenAI-only columns to keep
openai_columns = [
    "question",
    "predicted_answer_openai",
    "predicted_explanation_openai",
    "jaccard_similarity_openai",
    "simulatability_openai",
    "prediction_drop_openai",
    "sufficiency_score_openai",
    "necessity_score_openai",
    "explanation_similarity_openai",
    "explanation_sensitivity_openai",
    "text_quality_openai_rouge1",
    "text_quality_openai_rouge2",
    "text_quality_openai_rougeL",
    "text_quality_openai_bleu",
    "text_quality_openai_bertscore_precision",
    "text_quality_openai_bertscore_recall",
    "text_quality_openai_bertscore_f1",
    "text_quality_openai_readability",
    "text_quality_openai_fluency",
    "robustness_openai_counterfactual_score",
    "robustness_openai_paraphrase_consistency",
    "robustness_openai_adversarial_robustness",
    "robustness_openai_noise_sensitivity",
    "robustness_openai_domain_transfer_robustness",
    "overall_prediction_drop_openai",
    "overall_accuracy_openai",
    "overall_completeness_openai",
    "overall_consistency_openai",
    "overall_explanation_stability_openai",
    "overall_logical_consistency_openai",
    "overall_temporal_consistency_openai"
]

# Read both CSVs
df1 = pd.read_csv(file1)
df2 = pd.read_csv(file2)

# Select only the OpenAI columns
df1_openai = df1[openai_columns]
df2_openai = df2[openai_columns]

# Concatenate and save
combined = pd.concat([df1_openai, df2_openai], ignore_index=True)
combined.to_csv(output_file, index=False)
print(f"Combined file saved to {output_file}")