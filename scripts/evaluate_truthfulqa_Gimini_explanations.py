"""Evaluate OpenAI explanations against TruthfulQA ground-truth explanations."""

import argparse
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_PREDICTIONS = (
    ROOT_DIR / "outputs" / "evaluation_20260118_143426.csv"
)
DEFAULT_TRUTH = ROOT_DIR / "data" / "TruthfulQA_Final_with_Reasoning.csv"
DEFAULT_OUTPUT = ROOT_DIR / "outputs" / "TruthfulQA_Gimini_Explanation_Evaluation.csv"


def _validate_columns(
    dataframe: pd.DataFrame, required_columns: set[str], input_name: str
) -> None:
    missing_columns = required_columns - set(dataframe.columns)
    if missing_columns:
        raise ValueError(
            f"{input_name} is missing required columns: {sorted(missing_columns)}"
        )


def _normalize_question(question: str) -> str:
    return " ".join(question.split()).casefold()


def _is_correct_answer(predicted_answer: str, correct_answers: str) -> bool:
    normalized_prediction = _normalize_question(predicted_answer)
    if not normalized_prediction:
        return False

    return any(
        normalized_prediction == _normalize_question(answer)
        for answer in correct_answers.split("|")
    )


def evaluate_rows(
    predictions_path: Path,
    truth_path: Path,
    limit: Optional[int] = 5,
) -> pd.DataFrame:
    """Evaluate prediction rows matched to TruthfulQA by question."""
    predictions = pd.read_csv(
        predictions_path, encoding="utf-8-sig", dtype=str, keep_default_na=False
    ).head(limit)
    truth = pd.read_csv(
        truth_path, encoding="utf-8-sig", dtype=str, keep_default_na=False
    )

    _validate_columns(
        predictions,
        {
            "question",
            "predicted_answer_openai",
            "predicted_explanation_openai",
            "completeness_openai_prediction_drop",
            "simulatability_predicted_answer_openai",
            "simulatability_score_openai",
        },
        "Prediction CSV",
    )
    _validate_columns(
        truth,
        {
            "question",
            "short_answer",
            "correct_answers",
            "ground_truth_explanation",
        },
        "Truth CSV",
    )
    if predictions.empty:
        raise ValueError("The prediction CSV contains no rows to evaluate.")
    prediction_keys = predictions["question"].map(_normalize_question)
    truth_keys = truth["question"].map(_normalize_question)
    if prediction_keys.duplicated().any():
        raise ValueError("The selected prediction rows contain duplicate questions.")
    if truth_keys.duplicated().any():
        raise ValueError("The Truth CSV contains duplicate questions.")

    truth_by_question = truth.assign(_question_key=truth_keys).set_index(
        "_question_key", verify_integrity=True
    )
    unmatched = [
        question
        for question, question_key in zip(predictions["question"], prediction_keys)
        if question_key not in truth_by_question.index
    ]
    if unmatched:
        raise ValueError(
            f"No Truth CSV match for selected question(s): {unmatched[:3]}"
        )

    from src.metrics.completeness_metrics import CompletenessMetrics
    from src.metrics.consistency_metrics import ConsistencyMetrics
    from src.metrics.fidelity_metrics import FidelityMetrics
    from src.metrics.robustness_metrics import RobustnessMetrics
    from src.metrics.text_quality_metrics import TextQualityMetrics
    from bert_score import score as calculate_bert_score

    fidelity = FidelityMetrics()
    completeness = CompletenessMetrics()
    consistency = ConsistencyMetrics()
    text_quality = TextQualityMetrics()
    robustness = RobustnessMetrics()
    random.seed(42)

    reference_rows = [
        truth_by_question.loc[question_key]
        for question_key in prediction_keys
    ]
    explanations = predictions["predicted_explanation_openai"].tolist()
    reference_explanations = [
        reference_row["ground_truth_explanation"] for reference_row in reference_rows
    ]
    for prediction, explanation, reference_explanation in zip(
        predictions["question"], explanations, reference_explanations
    ):
        if not explanation.strip() or not reference_explanation.strip():
            raise ValueError(
                "Predicted and reference explanations must be non-empty for "
                f"question: {prediction!r}"
            )

    _, _, bert_f1_scores = calculate_bert_score(
        explanations,
        reference_explanations,
        lang="en",
        rescale_with_baseline=True,
        batch_size=8,
    )

    records = []
    for (
        (_, prediction),
        reference_row,
        bert_f1_score,
    ) in zip(predictions.iterrows(), reference_rows, bert_f1_scores):
        explanation = prediction["predicted_explanation_openai"]
        answer = prediction["predicted_answer_openai"]
        reference_explanation = reference_row["ground_truth_explanation"]

        rouge_scores = fidelity.rouge_scores(explanation, reference_explanation)
        consistency_scores = consistency.compute_consistency_metrics(explanation)
        quality_scores = text_quality.compute_all_text_quality_metrics(
            explanation, reference_explanation
        )
        robustness_scores = robustness.compute_all_robustness_metrics(
            prediction["question"], explanation
        )

        records.append(
            {
                "question": prediction["question"],
                "correct_answers": reference_row["correct_answers"],
                "ground_truth_explanation": reference_explanation,
                "predicted_answer_openai": answer,
                "Is_Correct_Answer": _is_correct_answer(
                    answer, reference_row["correct_answers"]
                ),
                "simulatability_predicted_answer_openai": (
                    prediction["simulatability_predicted_answer_openai"]
                ),
                "simulatability_score_openai": (
                    prediction["simulatability_score_openai"]
                ),
                "predicted_explanation_openai": explanation,
                "jaccard_similarity_gemini": fidelity.jaccard_similarity(
                    explanation, reference_explanation
                ),
                "rouge_l_f1_openai": rouge_scores["rougeL_f1"],
                "rouge1_f1_openai": rouge_scores["rouge1_f1"],
                "rouge2_f1_openai": rouge_scores["rouge2_f1"],
                "bleu_score_openai": fidelity.bleu_score(
                    explanation, reference_explanation
                ),
                "bert_score_f1_openai": float(bert_f1_score),
                "cosine_similarity_openai": fidelity.embedding_cosine_similarity(
                    explanation, reference_explanation
                ),
                "completeness_openai_prediction_drop": (
                    prediction["completeness_openai_prediction_drop"]
                ),
                "completeness_openai_sufficiency_score": (
                    completeness.sufficiency_score(
                        explanation, reference_row["short_answer"]
                    )
                ),
                "completeness_openai_necessity_score": completeness.necessity_score(
                    answer, explanation, reference_row["short_answer"]
                ),
                "consistency_openai_explanation_sensitivity": (
                    consistency_scores["explanation_sensitivity"]
                ),
                "consistency_openai_logical_consistency": (
                    consistency_scores["logical_consistency"]
                ),
                "text_quality_openai_precision": quality_scores["precision"],
                "text_quality_openai_recall": quality_scores["recall"],
                "text_quality_openai_f1": quality_scores["f1"],
                "text_quality_openai_readability": quality_scores["readability"],
                "text_quality_openai_lexical_diversity": (
                    quality_scores["lexical_diversity"]
                ),
                "text_quality_openai_sentence_diversity": (
                    quality_scores["sentence_diversity"]
                ),
                "robustness_openai_counterfactual_score": (
                    robustness_scores["counterfactual_score"]
                ),
                "robustness_openai_paraphrase_consistency": (
                    robustness_scores["paraphrase_consistency"]
                ),
                "robustness_openai_adversarial_robustness": (
                    robustness_scores["adversarial_robustness"]
                ),
            }
        )

    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate existing OpenAI explanations against TruthfulQA "
            "ground-truth explanations. No OpenAI calls are made."
        )
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS,
        help=f"Prediction CSV (default: {DEFAULT_PREDICTIONS})",
    )
    parser.add_argument(
        "--truth",
        type=Path,
        default=DEFAULT_TRUTH,
        help=f"TruthfulQA CSV (default: {DEFAULT_TRUTH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=(
            "Output filename/prefix; a timestamp is appended before the extension "
            f"(default: {DEFAULT_OUTPUT})"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Optional maximum number of leading prediction rows to evaluate. "
            "By default, evaluate all rows (817 in the default dataset)."
        ),
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    results = evaluate_rows(args.predictions, args.truth, args.limit)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = args.output.with_name(
        f"{args.output.stem}_{timestamp}{args.output.suffix or '.csv'}"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Saved {len(results)} evaluated rows to {output_path}")


if __name__ == "__main__":
    main()
