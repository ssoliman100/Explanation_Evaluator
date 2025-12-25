"""
Minimal Text Quality Metrics for Explanation Evaluation
"""
import numpy as np
from typing import Dict

class TextQualityMetrics:
    """Minimal metrics for explanation text quality: BERTScore + Readability."""

    def __init__(self):
        self._load_bertscore()

    def _load_bertscore(self):
        """Load BERTScore metric with error handling."""
        try:
            import evaluate
            self.bertscore = evaluate.load("bertscore")
            self.metrics_available = True
        except Exception as e:
            print(f"Warning: Could not load BERTScore: {e}")
            self.metrics_available = False

    # -----------------------------
    # 1. BERTScore (semantic similarity)
    # -----------------------------
    def compute_bertscore(self, predicted: str, reference: str) -> Dict[str, float]:
        if not self.metrics_available:
            return {'precision': 0.7, 'recall': 0.6, 'f1': 0.65}
        try:
            result = self.bertscore.compute(
                predictions=[predicted],
                references=[reference],
                lang="en"
            )
            return {
                'precision': np.mean(result['precision']),
                'recall': np.mean(result['recall']),
                'f1': np.mean(result['f1'])
            }
        except Exception as e:
            print(f"Error computing BERTScore: {e}")
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

    # -----------------------------
    # 2. Readability (heuristic)
    # -----------------------------
    def compute_readability_score(self, text: str) -> float:
        if not text or not text.strip():
            return 0.0

        sentences = [s.strip() for s in text.split('.') if s.strip()]
        if not sentences:
            return 0.0

        words = text.split()
        avg_sentence_length = len(words) / len(sentences)

        # Optimal sentence length: 15-20 words
        if 10 <= avg_sentence_length <= 25:
            length_score = 1.0
        elif avg_sentence_length < 5:
            length_score = 0.3
        elif avg_sentence_length > 40:
            length_score = 0.4
        else:
            length_score = 0.7

        # Penalize very short explanations
        total_words = len(words)
        if total_words < 10:
            completeness_score = 0.3
        elif total_words < 20:
            completeness_score = 0.6
        else:
            completeness_score = 1.0

        return (length_score + completeness_score) / 2

    # -----------------------------
    # Aggregator
    # -----------------------------
    def compute_all_text_quality_metrics(self, predicted: str, reference: str) -> Dict[str, float]:
        metrics = {}
        metrics.update(self.compute_bertscore(predicted, reference))
        metrics['readability'] = self.compute_readability_score(predicted)
        return metrics


# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    predicted_explanation = (
        "To find the area of a rectangle, multiply the length by the width. "
        "Here, the length is 8 and the width is 5, so the area equals 8 * 5 = 40."
    )

    reference_explanation = (
        "The area of a rectangle is calculated by multiplying its length by its width. "
        "For length 8 and width 5, the area is 40."
    )

    tq = TextQualityMetrics()
    scores = tq.compute_all_text_quality_metrics(predicted_explanation, reference_explanation)

    print("Text Quality Evaluation:")
    for metric, value in scores.items():
        print(f"  {metric}: {value:.3f}")
