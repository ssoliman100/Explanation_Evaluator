"""
Completeness metrics for explanation evaluation (per-question).
Measures per-example Prediction Drop, Sufficiency, and Necessity.
Prediction Drop is computed using a two-step LLM procedure:
Step 1: Ask the model the question → get predicted answer and explanation.
Step 2: Ask the model the same question with its predicted explanation → get simulated answer.
PD = 1 if simulated answer matches original predicted answer, else 0.
Sufficiency is content-based and distinct from Simulatability.
"""

from typing import Dict, List
from difflib import SequenceMatcher


class CompletenessMetrics:
    """Per-question completeness evaluation."""

    @staticmethod
    def prediction_drop_two_step(
        predicted_answer: str,
        predicted_explanation: str,
        simulated_answer: str
    ) -> float:
        """
        Compute Prediction Drop (PD) per example using two-step LLM evaluation.

        Args:
            predicted_answer: Original predicted answer (Step 1)
            predicted_explanation: Model's generated explanation (Step 1)
            simulated_answer: Answer obtained by feeding (question + predicted explanation) to LLM (Step 2)

        Returns:
            float: 1.0 if simulated answer matches original prediction, else 0.0
        """
        return 1.0 if simulated_answer.strip().lower() == predicted_answer.strip().lower() else 0.0

    @staticmethod
    def sufficiency_score(
        explanation: str,
        ground_truth_answer: str
    ) -> float:
        """
        Compute sufficiency — how well the explanation alone contains the ground truth answer.
        Returns a continuous score in [0,1].
        """
        exp_clean = explanation.strip().lower()
        gt_clean = ground_truth_answer.strip().lower()

        # Exact substring match
        if gt_clean in exp_clean:
            return 1.0

        # Partial match using SequenceMatcher
        similarity = SequenceMatcher(None, exp_clean, gt_clean).ratio()
        return round(similarity, 4)

    @staticmethod
    def necessity_score(
        predicted_answer: str,
        explanation: str,
        ground_truth_answer: str
    ) -> float:
        """
        Compute necessity — how essential the explanation is for supporting the predicted answer.
        Returns a score in [0,1].
        """
        exp_sentences = [s.strip().lower() for s in explanation.split('.') if s.strip()]
        gt_clean = ground_truth_answer.strip().lower()
        pred_clean = predicted_answer.strip().lower()

        if not exp_sentences:
            return 0.0

        def sim(a: str, b: str) -> float:
            return SequenceMatcher(None, a, b).ratio()

        baseline = sim(" ".join(exp_sentences), gt_clean)
        # Boost if prediction itself is correct
        if pred_clean == gt_clean:
            baseline = max(baseline, 0.8)

        # Measure drop when removing each sentence
        drops: List[float] = []
        for i in range(len(exp_sentences)):
            reduced_exp = " ".join(exp_sentences[:i] + exp_sentences[i+1:])
            reduced_sim = sim(reduced_exp, gt_clean)
            drops.append(max(0.0, baseline - reduced_sim))

        necessity = sum(drops) / (len(drops) * baseline) if baseline > 0 else 0.0
        return round(min(1.0, necessity), 4)

    def compute_all_completeness_metrics_per_example(
        self,
        predicted_answer: str,
        predicted_explanation: str,
        simulated_answer: str,
        ground_truth_answer: str
    ) -> Dict[str, float]:
        """
        Compute all completeness metrics for a single example.

        Args:
            predicted_answer: Original predicted answer from Step 1
            predicted_explanation: Model's explanation from Step 1
            simulated_answer: Answer obtained from Step 2 (question + predicted explanation)
            ground_truth_answer: Correct answer for sufficiency/necessity

        Returns:
            Dictionary with keys: 'prediction_drop', 'sufficiency_score', 'necessity_score'
        """
        return {
            'prediction_drop': self.prediction_drop_two_step(
                predicted_answer, predicted_explanation, simulated_answer
            ),
            'sufficiency_score': self.sufficiency_score(
                predicted_explanation, ground_truth_answer
            ),
            'necessity_score': self.necessity_score(
                predicted_answer, predicted_explanation, ground_truth_answer
            )
        }


# ================= Example Usage =================
if __name__ == "__main__":
    cm = CompletenessMetrics()

    # Step 1: LLM predicts answer + explanation
    predicted_answer = "Paris"
    predicted_explanation = "The capital city of France is Paris."

    # Step 2: Feed question + predicted explanation to LLM → simulated answer
    simulated_answer = "Paris"

    # Ground truth answer for sufficiency and necessity
    ground_truth_answer = "Paris"

    metrics = cm.compute_all_completeness_metrics_per_example(
        predicted_answer,
        predicted_explanation,
        simulated_answer,
        ground_truth_answer
    )

    print(metrics)
    # Expected: {'prediction_drop': 1.0, 'sufficiency_score': 1.0, 'necessity_score': 1.0}
