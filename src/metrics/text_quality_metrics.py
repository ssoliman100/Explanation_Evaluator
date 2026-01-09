"""
Improved Text Quality Metrics for Explanation Evaluation
"""
import numpy as np
import re
from typing import Dict
from textstat import flesch_reading_ease  # pip install textstat
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from collections import Counter

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class TextQualityMetrics:
    """Comprehensive text quality metrics: semantic, readability, fluency, diversity."""

    def __init__(self):
        self._load_bertscore()
        self.stopwords = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 
                             'on', 'at', 'to', 'for', 'of', 'with', 'by'])

    def _load_bertscore(self):
        """Load BERTScore with fallback to cosine similarity."""
        try:
            import evaluate
            self.bertscore = evaluate.load("bertscore")
            self.has_bertscore = True
        except:
            print("Warning: BERTScore unavailable, using TF-IDF similarity")
            self.has_bertscore = False

    def compute_flesch_reading_ease(self, text: str) -> float:
        """Flesch Reading Ease (0-100, higher = easier to read)."""
        try:
            return flesch_reading_ease(text)
        except:
            return 0.0

    def compute_sentence_diversity(self, text: str) -> float:
        """TTR (Type-Token Ratio) for sentence length diversity."""
        sentences = [s.strip() for s in sent_tokenize(text) if len(s.strip()) > 10]
        if len(sentences) < 2:
            return 0.5
        
        lengths = [len(word_tokenize(s)) for s in sentences]
        return 1.0 - np.std(lengths) / (np.mean(lengths) + 1e-8)

    def compute_lexical_diversity(self, text: str) -> float:
        """Lexical diversity (TTR): unique words / total words."""
        words = [w.lower() for w in word_tokenize(text) if w.isalpha()]
        if len(words) == 0:
            return 0.0
        return len(set(words)) / len(words)

    def compute_tf_idf_similarity(self, pred: str, ref: str) -> Dict[str, float]:
        """TF-IDF cosine similarity fallback."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        
        vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
        tfidf_matrix = vectorizer.fit_transform([pred, ref])
        sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        
        return {'precision': sim, 'recall': sim, 'f1': sim}

    def compute_bertscore(self, predicted: str, reference: str) -> Dict[str, float]:
        if self.has_bertscore:
            try:
                result = self.bertscore.compute(
                    predictions=[predicted], references=[reference], lang="en"
                )
                return {
                    'precision': float(np.mean(result['precision'])),
                    'recall': float(np.mean(result['recall'])),
                    'f1': float(np.mean(result['f1']))
                }
            except Exception as e:
                print(f"BERTScore failed: {e}")
        
        # Dynamic TF-IDF fallback
        return self.compute_tf_idf_similarity(predicted, reference)

    def compute_readability_composite(self, text: str) -> float:
        """Composite readability: Flesch + diversity + fluency."""
        if not text.strip():
            return 0.0
        
        flesch = self.compute_flesch_reading_ease(text)
        sent_div = self.compute_sentence_diversity(text)
        lex_div = self.compute_lexical_diversity(text)
        
        # Normalize Flesch (0-100) -> 0-1, weight components
        flesch_norm = min(max(flesch / 100.0, 0), 1)
        
        return 0.5 * flesch_norm + 0.25 * sent_div + 0.25 * lex_div

    def compute_all_text_quality_metrics(self, predicted: str, reference: str) -> Dict[str, float]:
        """Compute all text quality metrics."""
        metrics = {}
        
        # Semantic similarity
        bert_metrics = self.compute_bertscore(predicted, reference)
        metrics.update(bert_metrics)
        
        # Structural quality of prediction
        metrics['readability'] = self.compute_readability_composite(predicted)
        metrics['lexical_diversity'] = self.compute_lexical_diversity(predicted)
        metrics['sentence_diversity'] = self.compute_sentence_diversity(predicted)
        
        return metrics

# Example usage
if __name__ == "__main__":
    tq = TextQualityMetrics()
    
    test_cases = [
        ("Short match", "Area = length × width.", "Area is length times width."),
        ("Long mismatch", "The model explains everything perfectly.", "Area = 40."),
        ("Complex explanation", "To compute area: multiply length (8) by width (5) = 40.", "Area formula: length × width = 40 sq units."),
    ]
    
    for name, pred, ref in test_cases:
        print(f"\n--- {name} ---")
        scores = tq.compute_all_text_quality_metrics(pred, ref)
        for metric, value in scores.items():
            print(f"  {metric:18}: {value:.3f}")
