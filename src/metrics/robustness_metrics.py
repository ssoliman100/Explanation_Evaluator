"""
Robustness metrics for explanation evaluation.
"""
import random
import re
from typing import Dict


class RobustnessMetrics:
    """Core robustness metrics: counterfactual, paraphrase, adversarial."""

    # --------------------------------------------------------------
    # 1. COUNTERFACTUAL ROBUSTNESS
    # --------------------------------------------------------------
    @staticmethod
    def counterfactual_score(question: str, explanation: str) -> float:
        """
        Counterfactual robustness score (0-1).

        In practice, this would:
        1. Generate small perturbations of the question.
        2. Query the LLM for new explanations.
        3. Compare with the original explanation.

        Here we use a heuristic proxy.
        """
        explanation_words = len(explanation.split())

        # More detailed explanations → more robust to counterfactual changes
        detail_score = min(explanation_words / 50, 1.0)

        base_score = 0.5 + detail_score * 0.3
        noise = random.uniform(-0.1, 0.1)

        return max(0.0, min(1.0, base_score + noise))

    # --------------------------------------------------------------
    # 2. PARAPHRASE CONSISTENCY
    # --------------------------------------------------------------
    @staticmethod
    def paraphrase_consistency(question: str, explanation: str) -> float:
        """
        Paraphrase consistency score (0-1).

        In practice:
        1. Paraphrase the question.
        2. Ask the model again.
        3. Compare explanations.

        Here: detect key reasoning cues in explanation.
        """
        has_key_math_terms = any(
            term in explanation.lower()
            for term in ['formula', 'equation', 'calculate', 'solve', 'step', 'therefore']
        )

        base_score = 0.8 if has_key_math_terms else 0.6

        noise = random.uniform(-0.15, 0.15)
        return max(0.0, min(1.0, base_score + noise))

    # --------------------------------------------------------------
    # 3. ADVERSARIAL ROBUSTNESS
    # --------------------------------------------------------------
    @staticmethod
    def adversarial_robustness(explanation: str) -> float:
        """
        Adversarial robustness score (0-1).

        Measures stability of explanations under adversarial distractions
        or malformed inputs (heuristic proxy).
        """
        sentences = explanation.split('.')
        sentence_count = len([s for s in sentences if s.strip()])

        # Multi-step structure → stronger robustness
        if sentence_count >= 3:
            structure_score = 0.8
        elif sentence_count >= 2:
            structure_score = 0.6
        else:
            structure_score = 0.4

        # Mathematical / logical rigor indicators
        has_numbers = bool(re.search(r'\d+', explanation))
        has_operations = any(op in explanation for op in ['+', '-', '*', '/', '='])
        rigor_score = 0.2 * (has_numbers + has_operations)

        total_score = structure_score + rigor_score
        return min(1.0, total_score)

    # --------------------------------------------------------------
    # FINAL AGGREGATOR
    # --------------------------------------------------------------
    def compute_all_robustness_metrics(
        self,
        question: str,
        explanation: str
    ) -> Dict[str, float]:
        """
        Compute only the selected important robustness metrics.
        """
        return {
            'counterfactual_score': self.counterfactual_score(question, explanation),
            'paraphrase_consistency': self.paraphrase_consistency(question, explanation),
            'adversarial_robustness': self.adversarial_robustness(explanation)
        }

# ---------------------------------------------
# Example usage of RobustnessMetrics
# ---------------------------------------------
# from robustness_metrics import RobustnessMetrics  # if saved in a file
# OR simply use the class directly if included inline


# Sample input
question = "If a rectangle has a length of 8 and a width of 5, what is its area?"
explanation = (
    "To find the area of a rectangle, multiply the length by the width. "
    "Here, the length is 8 and the width is 5, so the area equals 8 * 5 = 40. "
    "Therefore, the area is 40 square units."
)

# Instantiate the evaluator
robust = RobustnessMetrics()

# Compute all selected robustness metrics
scores = robust.compute_all_robustness_metrics(
    question=question,
    explanation=explanation
)

# Print results
print("Robustness Evaluation:")
for metric, value in scores.items():
    print(f"  {metric}: {value:.3f}")
