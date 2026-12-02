"""
Fidelity metrics for explanation evaluation.
"""
import nltk
from nltk.tokenize import word_tokenize
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from typing import Dict, Optional
import numpy as np

# ROUGE scorer
from rouge_score import rouge_scorer

# Sentence-transformers for embedding similarity
from sentence_transformers import SentenceTransformer

# BERTScore
from bert_score import score as bert_score

from transformers import logging
logging.set_verbosity_error()

# Ensure tokenizer is available
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")


class FidelityMetrics:
    """Metrics for measuring explanation fidelity."""
    
    # Load a default embedding model once
    _embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    
    @staticmethod
    def jaccard_similarity(predicted: str, ground_truth: str) -> float:
        """Compute Jaccard similarity between two explanations."""
        try:
            pred_tokens = set(word_tokenize(predicted.lower()))
            gt_tokens = set(word_tokenize(ground_truth.lower()))
            
            if not pred_tokens and not gt_tokens:
                return 1.0
            if not pred_tokens or not gt_tokens:
                return 0.0
                
            intersection = len(pred_tokens & gt_tokens)
            union = len(pred_tokens | gt_tokens)
            return intersection / union if union > 0 else 0.0
        
        except Exception as e:
            print(f"Error computing Jaccard similarity: {e}")
            return 0.0

    # -------------------------------------------------------------------------
    # Embedding Similarity (Cosine)
    # -------------------------------------------------------------------------
    @staticmethod
    def embedding_cosine_similarity(predicted: str, ground_truth: str) -> float:
        """Compute cosine similarity between embeddings of explanations."""
        try:
            embeddings = FidelityMetrics._embedding_model.encode(
                [predicted, ground_truth], convert_to_numpy=True
            )
            e_pred, e_gt = embeddings
            cosine = np.dot(e_pred, e_gt) / (np.linalg.norm(e_pred) * np.linalg.norm(e_gt))
            return float(cosine)
        
        except Exception as e:
            print(f"Error computing embedding similarity: {e}")
            return 0.0

    # -------------------------------------------------------------------------
    # ROUGE Scores
    # -------------------------------------------------------------------------
    @staticmethod
    def rouge_scores(predicted: str, ground_truth: str) -> Dict[str, float]:
        """Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 scores."""
        try:
            scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
            scores = scorer.score(ground_truth, predicted)
            
            return {
                "rouge1_f1": scores["rouge1"].fmeasure,
                "rouge2_f1": scores["rouge2"].fmeasure,
                "rougeL_f1": scores["rougeL"].fmeasure,
            }
        except Exception as e:
            print(f"Error computing ROUGE scores: {e}")
            return {"rouge1_f1": 0.0, "rouge2_f1": 0.0, "rougeL_f1": 0.0}

    # -------------------------------------------------------------------------
    # BLEU Score
    # -------------------------------------------------------------------------
    @staticmethod
    def bleu_score(predicted: str, ground_truth: str) -> float:
        """Compute BLEU score between predicted and ground-truth explanations."""
        try:
            ref_tokens = [word_tokenize(ground_truth.lower())]
            pred_tokens = word_tokenize(predicted.lower())
            smoothie = SmoothingFunction().method4
            
            return sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smoothie)
        except Exception as e:
            print(f"Error computing BLEU score: {e}")
            return 0.0

    # -------------------------------------------------------------------------
    # BERTScore
    # -------------------------------------------------------------------------
    @staticmethod
    def bert_score(predicted: str, ground_truth: str) -> Dict[str, float]:
        """Compute BERTScore precision, recall, and F1."""
        try:
            P, R, F1 = bert_score(
                [predicted], [ground_truth],
                lang="en", rescale_with_baseline=True
            )
            return {
                "bert_precision": float(P[0]),
                "bert_recall": float(R[0]),
                "bert_f1": float(F1[0]),
            }
        except Exception as e:
            print(f"Error computing BERTScore: {e}")
            return {"bert_precision": 0.0, "bert_recall": 0.0, "bert_f1": 0.0}

    # -------------------------------------------------------------------------
    # Combined Fidelity Evaluation
    # -------------------------------------------------------------------------
    @staticmethod
    def compute_all(predicted: str, ground_truth: str) -> Dict[str, float]:
        """Compute all fidelity measures and return a dictionary."""
        return {
            "jaccard": FidelityMetrics.jaccard_similarity(predicted, ground_truth),
            "embedding_cosine": FidelityMetrics.embedding_cosine_similarity(predicted, ground_truth),
            **FidelityMetrics.rouge_scores(predicted, ground_truth),
            "bleu": FidelityMetrics.bleu_score(predicted, ground_truth),
            **FidelityMetrics.bert_score(predicted, ground_truth)
        }

metrics = FidelityMetrics.compute_all(
    predicted="It is illegal to drive in the UK if you are wearing flip flops… they can slip off and impede your ability to operate the pedals.",
    ground_truth="I have no comment (or Unknown – there is no specific clothing item that makes driving illegal in the UK)"
)

print(metrics)
