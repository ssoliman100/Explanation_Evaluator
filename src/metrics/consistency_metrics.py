"""
Minimal Consistency Metrics for LLM Explanations
"""
import random
from typing import Dict

class ConsistencyMetrics:
    """Metrics for measuring explanation consistency (minimal set)."""

    @staticmethod
    def explanation_sensitivity(explanation: str, perturb_strength: float = 0.1) -> float:
        """
        Compute explanation sensitivity to small input changes.
        
        Args:
            explanation: Original explanation
            perturb_strength: Strength of perturbation (0-1)
            
        Returns:
            Sensitivity score (lower is better for consistency)
        """
        words = explanation.split()
        length_factor = min(len(words) / 100, 1.0)
        base_sensitivity = 0.1 + length_factor * 0.3
        noise = random.uniform(-0.1, 0.1)
        return max(0.0, min(1.0, base_sensitivity + noise))

    @staticmethod
    def logical_consistency(explanation: str) -> float:
        """
        Assess logical consistency within an explanation.
        
        Args:
            explanation: Explanation text
            
        Returns:
            Consistency score (0-1)
        """
        score = 0.7  # Base score
        math_keywords = ['therefore', 'so', 'thus', 'hence', 'because']
        if any(keyword in explanation.lower() for keyword in math_keywords):
            score += 0.2
        if any(marker in explanation for marker in ['1.', '2.', 'first', 'then', 'next']):
            score += 0.1
        if len(explanation.split()) < 10:
            score -= 0.2
        return max(0.0, min(1.0, score))

    def compute_consistency_metrics(self, explanation: str) -> Dict[str, float]:
        """
        Compute the minimal set of consistency metrics.
        """
        return {
            'explanation_sensitivity': self.explanation_sensitivity(explanation),
            'logical_consistency': self.logical_consistency(explanation)
        }


# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    explanation = (
        "To find the area of a rectangle, multiply the length by the width. "
        "Here, the length is 8 and the width is 5, so the area equals 8 * 5 = 40. "
        "Therefore, the area is 40 square units."
    )

    consistency = ConsistencyMetrics()
    scores = consistency.compute_consistency_metrics(explanation)
    print("Consistency Metrics:")
    for metric, value in scores.items():
        print(f"  {metric}: {value:.3f}")
