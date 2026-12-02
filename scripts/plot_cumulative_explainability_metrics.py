def plot_all_metrics_comparison(chat_df, gem_df, chat_metrics_dict, gem_metrics_dict, output_dir):
    """
    Plot a single grouped bar chart comparing the median, mean, and std for all metrics across all groups for ChatGPT and Gemini.
    """
    import numpy as np
    metric_labels = []
    chat_medians = []
    gem_medians = []
    chat_means = []
    gem_means = []
    chat_stds = []
    gem_stds = []
    for group_name in chat_metrics_dict.keys():
        chat_cols = chat_metrics_dict[group_name]
        gem_cols = gem_metrics_dict[group_name]
        for c, g in zip(chat_cols, gem_cols):
            if c in chat_df.columns and g in gem_df.columns:
                # Remove 'openai', 'Gemini', underscores, and the group/category name from the metric label, use title case
                base_name = c.replace('openai', '').replace('Gemini', '').replace('_', ' ').strip()
                # Remove the group/category name (case-insensitive) from the start if present
                if base_name.lower().startswith(group_name.lower()):
                    base_name = base_name[len(group_name):].strip()
                # Remove leading/trailing spaces and double spaces
                base_name = ' '.join(base_name.split())
                # Capitalize each word
                base_name = base_name.title()
                # Add the main category as the first line
                label = f"{group_name}\n{base_name}"
                metric_labels.append(label)
                chat_medians.append(chat_df[c].median())
                gem_medians.append(gem_df[g].median())
                chat_means.append(chat_df[c].mean())
                gem_means.append(gem_df[g].mean())
                chat_stds.append(chat_df[c].std())
                gem_stds.append(gem_df[g].std())
    x = np.arange(len(metric_labels))
    width = 0.12
    fig, ax = plt.subplots(figsize=(max(14, len(metric_labels)*0.9), 8))
    # Median
    ax.bar(x - width, chat_medians, width, label="ChatGPT Median", color="#1f77b4", alpha=0.8, hatch='//')
    ax.bar(x, gem_medians, width, label="Gemini Median", color="#ff7f0e", alpha=0.8)
    # Mean
    ax.bar(x + width*1.5, chat_means, width, label="ChatGPT Mean", color="#1f77b4", alpha=0.5, hatch='//')
    ax.bar(x + width*2.5, gem_means, width, label="Gemini Mean", color="#ff7f0e", alpha=0.5)
    # Std
    ax.bar(x + width*4, chat_stds, width, label="ChatGPT Std", color="#1f77b4", alpha=0.3, hatch='//')
    ax.bar(x + width*5, gem_stds, width, label="Gemini Std", color="#ff7f0e", alpha=0.3)
    ax.set_xticks(x + width)
    ax.set_xticklabels(metric_labels, rotation=45, ha='right')
    ax.set_ylabel("Score / Std")
    ax.set_title("Median, Mean, and Std Comparison for All Metrics: ChatGPT vs Gemini\n(Calculated using TruthfulQA dataset for both Google Gemini-pro and ChatGPT 3.5 models)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    filename = os.path.join(output_dir, "all_metrics_median_mean_std_comparison.png")
    plt.savefig(filename, dpi=200)
    plt.close()
    print(f"Saved: {filename}")
def plot_summary_statistics(chat_df, gem_df, chat_metrics_dict, gem_metrics_dict, output_dir):
    """
    For each metric group, plot a grouped bar chart with all statistics (mean, median, min, max, std) for each metric, comparing ChatGPT and Gemini in one image.
    """
    import numpy as np
    stats = ["mean", "median", "min", "max", "std"]
    for group_name in chat_metrics_dict.keys():
        chat_cols = chat_metrics_dict[group_name]
        gem_cols = gem_metrics_dict[group_name]
        metric_labels = []
        chat_stats = {stat: [] for stat in stats}
        gem_stats = {stat: [] for stat in stats}
        for c, g in zip(chat_cols, gem_cols):
            if c in chat_df.columns and g in gem_df.columns:
                metric_labels.append(c.replace('openai', 'Gemini'))
                chat_stats["mean"].append(chat_df[c].mean())
                chat_stats["median"].append(chat_df[c].median())
                chat_stats["min"].append(chat_df[c].min())
                chat_stats["max"].append(chat_df[c].max())
                chat_stats["std"].append(chat_df[c].std())
                gem_stats["mean"].append(gem_df[g].mean())
                gem_stats["median"].append(gem_df[g].median())
                gem_stats["min"].append(gem_df[g].min())
                gem_stats["max"].append(gem_df[g].max())
                gem_stats["std"].append(gem_df[g].std())

        x = np.arange(len(metric_labels))
        width = 0.12
        fig, ax = plt.subplots(figsize=(max(10, len(metric_labels)*1.5), 6))
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        for i, stat in enumerate(stats):
            # ChatGPT bars
            ax.bar(x + (i-2)*width, chat_stats[stat], width, label=f"ChatGPT {stat}", color=colors[i], alpha=0.7, hatch='//')
            # Gemini bars
            ax.bar(x + (i-2)*width + width/2, gem_stats[stat], width, label=f"Gemini {stat}", color=colors[i], alpha=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels, rotation=30, ha='right')
        ax.set_ylabel("Score")
        ax.set_title(f"All statistics of {group_name} metrics: ChatGPT vs Gemini")
        # Only show unique legend entries
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), fontsize=8)
        plt.tight_layout()
        filename = os.path.join(output_dir, f"{group_name.lower()}_all_stats_comparison.png")
        plt.savefig(filename, dpi=200)
        plt.close()
        print(f"Saved: {filename}")
import os
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# User configuration
# -----------------------------
# File 1: ChatGPT results
CHATGPT_FILE = r"C:\Explanation_Evaluator\outputs\evaluation_20260118_143426.csv"

# File 2: Gemini results
GEMINI_FILE = r"C:\Explanation_Evaluator\outputs\evaluation_20260511_172750.csv"

# Where to save figures
OUTPUT_DIR = r"C:\Explanation_Evaluator\outputs\plots"

# -----------------------------
# Metric groups for each model
# -----------------------------
CHATGPT_METRICS = {
    "Fidelity": [
        "jaccard_similarity_openai",
        "bert_score_f1_openai",
    ],
    "Completeness": [
        "completeness_openai_prediction_drop",
        "completeness_openai_sufficiency_score",
        "completeness_openai_necessity_score",
    ],
    "Consistency": [
        "consistency_openai_explanation_sensitivity",
        "consistency_openai_logical_consistency",
    ],
    "Text_Quality": [
        "text_quality_openai_readability",
    ],
    "Robustness": [
        "robustness_openai_counterfactual_score",
        "robustness_openai_paraphrase_consistency",
        "robustness_openai_adversarial_robustness",
    ],
}

GEMINI_METRICS = {
   "Fidelity": [
        "jaccard_similarity_openai",
        "bert_score_f1_openai",
    ],
    "Completeness": [
        "completeness_openai_prediction_drop",
        "completeness_openai_sufficiency_score",
        "completeness_openai_necessity_score",
    ],
    "Consistency": [
        "consistency_openai_explanation_sensitivity",
        "consistency_openai_logical_consistency",
    ],
    "Text_Quality": [
        "text_quality_openai_readability",
    ],
    "Robustness": [
        "robustness_openai_counterfactual_score",
        "robustness_openai_paraphrase_consistency",
        "robustness_openai_adversarial_robustness",
    ],
}


def ensure_output_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_eval_file(path: str) -> pd.DataFrame:
    """Load a CSV evaluation file and do basic checks."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"File is empty: {path}")
    return df


def cumulative_mean(df: pd.DataFrame, cols):
    """Return a DataFrame with cumulative mean for each column in cols."""
    out = pd.DataFrame(index=df.index)
    for c in cols:
        if c not in df.columns:
            raise KeyError(f"Column '{c}' not found in DataFrame")
        out[c] = df[c].expanding().mean()
    return out


def plot_group_cumulative(
    chat_df: pd.DataFrame,
    gem_df: pd.DataFrame,
    chat_metrics,
    gem_metrics,
    group_name: str,
    output_dir: str,
):
    """
    Plot cumulative means for a metric group comparing ChatGPT vs Gemini.

    X-axis: example index (1..N)
    Y-axis: cumulative mean value.
    One line per metric per model.
    """
    chat_cum = cumulative_mean(chat_df, chat_metrics)
    gem_cum = cumulative_mean(gem_df, gem_metrics)

    plt.figure(figsize=(10, 6))

    x_chat = range(1, len(chat_cum) + 1)
    x_gem = range(1, len(gem_cum) + 1)

    # Plot ChatGPT metrics
    for col in chat_cum.columns:
        plt.plot(x_chat, chat_cum[col], label=f"ChatGPT - {col}")

    # Plot Gemini metrics, replacing 'openai' with 'Gemini' in legend
    for col in gem_cum.columns:
        legend_col = col.replace('openai', 'Gemini')
        plt.plot(
            x_gem,
            gem_cum[col],
            linestyle="--",
            label=f"Gemini - {legend_col}",
        )

    plt.xlabel("Number of evaluated examples (TruthfulQA)")
    plt.ylabel("Cumulative mean score")
    plt.title(f"Cumulative {group_name} metrics: ChatGPT vs Gemini")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    filename = os.path.join(
        output_dir, f"cumulative_{group_name.lower()}_metrics.png"
    )
    plt.savefig(filename, dpi=200)
    plt.close()
    print(f"Saved: {filename}")


def main():
    ensure_output_dir(OUTPUT_DIR)

    chat_df = load_eval_file(CHATGPT_FILE)
    gem_df = load_eval_file(GEMINI_FILE)

    # For each group, plot cumulative curves comparing the two models
    for group_name in CHATGPT_METRICS.keys():
        chat_cols = CHATGPT_METRICS[group_name]
        gem_cols = GEMINI_METRICS[group_name]
        plot_group_cumulative(
            chat_df, gem_df, chat_cols, gem_cols, group_name, OUTPUT_DIR
        )

    # Plot summary statistics (mean, median, min, max, std) for all groups
    plot_summary_statistics(chat_df, gem_df, CHATGPT_METRICS, GEMINI_METRICS, OUTPUT_DIR)

    # Plot a single comparison for all metrics (median, mean, std)
    plot_all_metrics_comparison(chat_df, gem_df, CHATGPT_METRICS, GEMINI_METRICS, OUTPUT_DIR)

    print("All cumulative, summary, and all-metrics comparison plots generated.")


if __name__ == "__main__":
    main()