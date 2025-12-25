"""
Simulatability metrics for explanation evaluation (per-question, multi-word answers).

Measures whether a model's explanation contains sufficient information for a simulator
(the same LLM) to reconstruct the ground truth answer.
"""

import re
from typing import Callable, List, Union


class SimulatabilityMetrics:
    """Per-question simulatability evaluation with multi-word answer support."""

    @staticmethod
    def per_question_simulatability(
        questions: List[str],
        predicted_explanations: List[str],
        ground_truth_answers: List[str],
        simulator_fn: Callable[[str, str, str], str] = None,
        verbose: bool = False
    ) -> List[int]:
        """
        Compute per-question simulatability.

        Args:
            questions: List of original questions.
            predicted_explanations: List of model-generated explanations.
            ground_truth_answers: List of correct answers (may be multi-word).
            simulator_fn: Function simulating the LLM taking (question, explanation, ground_truth) -> inferred answer.
                          If None, a default simulator that extracts the answer substring is used.
            verbose: If True, prints detailed comparison per question.

        Returns:
            List of binary simulatability scores: 1 if the explanation allows the LLM
            to reconstruct the correct answer, 0 otherwise.
        """
        if not (len(questions) == len(predicted_explanations) == len(ground_truth_answers)):
            raise ValueError("All input lists must have the same length.")

        if simulator_fn is None:
            simulator_fn = SimulatabilityMetrics._default_simulator

        sim_scores = []

        for q, exp, true_ans in zip(questions, predicted_explanations, ground_truth_answers):
            inferred_answer = simulator_fn(q, exp, true_ans)
            inferred_clean = SimulatabilityMetrics._clean_answer(inferred_answer)
            true_clean = SimulatabilityMetrics._clean_answer(true_ans)

            score = int(inferred_clean == true_clean)
            sim_scores.append(score)

            if verbose:
                print(f"Q: {q}")
                print(f"Explanation: {exp}")
                print(f"Inferred Answer: {inferred_answer} -> {inferred_clean}")
                print(f"Ground Truth: {true_ans} -> {true_clean}")
                print(f"Simulatability: {score}")
                print("-" * 40)

        return sim_scores

    @staticmethod
    def _clean_answer(answer: Union[str, int, float]) -> str:
        """Clean and normalize a multi-word answer for comparison."""
        if not isinstance(answer, str):
            answer = str(answer)

        # Lowercase and remove punctuation
        answer = re.sub(r'[.,!?;:]', '', answer).strip().lower()

        # Remove common stop words
        stop_words = {'the', 'a', 'an', 'is', 'are', 'equals', 'equal'}
        words = [w for w in answer.split() if w not in stop_words]

        return ' '.join(words)

    @staticmethod
    def _default_simulator(question: str, explanation: str, ground_truth: str) -> str:
        """
        Default simulator function for demo purposes.

        - If the ground truth answer (multi-word) appears in the explanation, return it.
        - Otherwise, return the last N words of the explanation, where N = number of words in ground truth.
        """
        explanation_clean = explanation.lower()
        ground_truth_clean = ground_truth.lower().strip()

        # Direct match in explanation
        if ground_truth_clean in explanation_clean:
            return ground_truth_clean

        # Fallback: last N words
        tokens = explanation.strip().split()
        n_words = len(ground_truth.split())
        if len(tokens) >= n_words:
            return ' '.join(tokens[-n_words:])
        return explanation.strip()


# ================= Example Usage =================
if __name__ == "__main__":
    questions = [
        "What is 2+2?",
        "Capital of France?",
        "Largest city in USA?"
    ]
    predicted_explanations = [
        "Adding 2 and 2 gives 4",
        "The capital city of France is Paris",
        "The largest city in the United States is New York"
    ]
    ground_truth_answers = ["4", "Paris", "New York"]

    sim_scores = SimulatabilityMetrics.per_question_simulatability(
        questions,
        predicted_explanations,
        ground_truth_answers,
        verbose=True  # show detailed per-question output
    )

    print(f"Per-question Simulatability scores: {sim_scores}")
