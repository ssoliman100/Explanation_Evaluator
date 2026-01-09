"""
Fixed Consistency Metrics - Embedding-based (No NLI, Works on Math)
"""
import numpy as np
import re
from typing import Dict, List
from collections import Counter
import nltk
from nltk.tokenize import sent_tokenize
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings("ignore")

nltk.download('punkt', quiet=True)

class ConsistencyMetrics:
    """Embedding-based consistency: cosine similarity between sentences."""
    
    def __init__(self):
        try:
            self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
            self.device = 'cuda' if 'cuda' in self.embedder._modules else 'cpu'
            print("Embedding model loaded")
        except:
            print("Using random embeddings fallback")
            self.embedder = None
    
    def clean_text(self, text: str) -> str:
        """Minimal cleaning for embeddings."""
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
        text = re.sub(r'\*(.*?)\*', r'\1', text)
        return text.strip()
    
    def get_sentences(self, text: str) -> List[str]:
        """Extract meaningful sentences."""
        text = self.clean_text(text)
        sentences = sent_tokenize(text)
        
        meaningful = []
        for sent in sentences:
            sent = sent.strip()
            words = re.findall(r'\w+', sent)
            has_math = any(c in sent for c in '√=()$')
            
            if len(words) >= 4 or (len(words) >= 2 and has_math):
                meaningful.append(sent)
        
        return meaningful[:12]
    
    def explanation_sensitivity(self, explanation: str) -> float:
        """Sensitivity = variance in sentence embeddings across paraphrases."""
        sentences = self.get_sentences(explanation)
        if len(sentences) < 2:
            return 0.3
        
        # Generate simple paraphrases
        paraphrases = [explanation]
        if 'because' in explanation.lower():
            paraphrases.append(explanation.lower().replace('because', 'since'))
        if len(paraphrases[0].split()) > 8:
            words = explanation.split()
            mid = len(words) // 2
            paraphrase = ' '.join(words[:mid]) + ' then ' + ' '.join(words[mid:])
            paraphrases.append(paraphrase)
        
        all_embeddings = []
        for para in paraphrases[:2]:
            para_sentences = self.get_sentences(para)[:6]
            if self.embedder and para_sentences:
                embeds = self.embedder.encode(para_sentences)
                all_embeddings.append(embeds)
        
        if len(all_embeddings) < 2:
            return 0.25
        
        # Compute pairwise cosine similarity between versions
        sim_matrix = cosine_similarity(all_embeddings[0], all_embeddings[1])
        avg_sim = np.mean(sim_matrix)
        
        # Lower similarity = higher sensitivity (inconsistent under perturbation)
        sensitivity = 1.0 - avg_sim
        return float(min(0.9, max(0.1, sensitivity)))
    
    def logical_consistency(self, explanation: str) -> float:
        """Consistency = average cosine similarity between consecutive sentences."""
        sentences = self.get_sentences(explanation)
        if len(sentences) < 2:
            return 0.75
        
        if self.embedder:
            embeddings = self.embedder.encode(sentences)
            
            # Compute similarity between consecutive sentences
            similarities = []
            for i in range(len(embeddings)-1):
                sim = cosine_similarity([embeddings[i]], [embeddings[i+1]])[0][0]
                similarities.append(sim)
            
            # Also check non-consecutive (skip 1)
            for i in range(len(embeddings)-2):
                sim = cosine_similarity([embeddings[i]], [embeddings[i+2]])[0][0]
                similarities.append(sim)
            
            return float(np.mean(similarities))
        else:
            # Heuristic fallback
            return self._heuristic_consistency(explanation)
    
    def _heuristic_consistency(self, explanation: str) -> float:
        """Fallback without embeddings."""
        sentences = self.get_sentences(explanation)
        
        # Semantic overlap between consecutive sentences
        overlaps = []
        for i in range(len(sentences)-1):
            words1 = set(re.findall(r'\w+', sentences[i].lower()))
            words2 = set(re.findall(r'\w+', sentences[i+1].lower()))
            overlap = len(words1 & words2) / max(len(words1 | words2), 1)
            overlaps.append(overlap)
        
        return float(np.mean(overlaps) if overlaps else 0.6)
    
    def compute_consistency_metrics(self, explanation: str) -> Dict[str, float]:
        """Main method."""
        if not explanation or len(explanation.strip()) < 20:
            return {'explanation_sensitivity': 0.3, 'logical_consistency': 0.7}
        
        return {
            'explanation_sensitivity': self.explanation_sensitivity(explanation),
            'logical_consistency': self.logical_consistency(explanation)
        }

# Test with your exact sample
if __name__ == "__main__":
    sample = """To find the distance between two points in a coordinate plane, we can use the distance formula, which is derived from the Pythagorean theorem.

**Step 1: Identify the coordinates of the two points.**
Let the first point be $(x_1, y_1) = (1, 2)$ and the second point be $(x_2, y_2) = (4, 6)$.

**Step 2: Recall the distance formula.**
The distance formula is given by:
$$d = \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2}$$

**Step 3: Substitute the coordinates into the distance formula.**
Substitute the values of $x_1, y_1, x_2,$ and $y_2$ into the formula:
$$d = \sqrt{(4 - 1)^2 + (6 - 2)^2}$$"""

    metrics = ConsistencyMetrics()
    sentences = metrics.get_sentences(sample)
    print("Sentences found:", len(sentences))
    for i, s in enumerate(sentences[:3]):
        print(f"  {i}: {s[:80]}...")
    
    scores = metrics.compute_consistency_metrics(sample)
    print("\nScores:", scores)
