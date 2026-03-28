"""
lattice_eval.py - Lattice-based ASR Evaluation

Instead of penalizing models using a flat string Ground Truth, a lattice
captures valid lexical, phonetical, and spelling variations sequentially.

Alignment Unit: Word level 
Justification: Word-level alignment natively handles full synonyms 
(e.g., 'किताबें' vs 'पुस्तकें') and number-to-text variations ('14' vs 'चौदह') 
perfectly without exploding the graph size, unlike character-level matching.
"""

from typing import List

class LatticeNode:
    def __init__(self, position: int, valid_words: set):
        self.position = position
        self.valid_words = valid_words

class Lattice:
    def __init__(self):
        self.bins: List[LatticeNode] = []
        
    def add_bin(self, words: List[str]):
        """Adds a sequential step (bin) to the lattice containing all valid synonyms."""
        self.bins.append(LatticeNode(len(self.bins), set(words)))

def compute_lattice_wer(lattice: Lattice, prediction: List[str]) -> float:
    """
    Compute Word Error Rate (WER) against a Lattice instead of a rigid string.
    Uses dynamic programming but permits soft-matching against any item in the lattice bin.
    """
    n_lattice = len(lattice.bins)
    n_pred = len(prediction)
    
    # Create distance matrix (dp)
    dp = [[0] * (n_pred + 1) for _ in range(n_lattice + 1)]
    
    # Initialization
    for i in range(1, n_lattice + 1):
        dp[i][0] = i
    for j in range(1, n_pred + 1):
        dp[0][j] = j
        
    # Standard DP computation with bin-matching
    for i in range(1, n_lattice + 1):
        for j in range(1, n_pred + 1):
            
            # Sub cost is 0 if predicted word is anywhere in the valid set for this specific position
            if prediction[j - 1] in lattice.bins[i - 1].valid_words:
                sub_cost = 0
            else:
                sub_cost = 1
                
            dp[i][j] = min(
                dp[i - 1][j] + 1,           # Deletion relative to reference
                dp[i][j - 1] + 1,           # Insertion relative to reference
                dp[i - 1][j - 1] + sub_cost # Substitution 
            )
            
    # Normalize by the length of the lattice Reference
    errors = dp[n_lattice][n_pred]
    wer = errors / n_lattice if n_lattice > 0 else 0.0
    return float(wer)

def run_lattice_evaluation():
    print("--- Lattice vs Rigid GT Evaluation ---\n")
    
    # Ground truth intent: He bought 14 books
    rigid_reference = ["उसने", "चौदह", "किताबें", "खरीदीं"]
    
    # Constructing Lattice with acceptable synonyms and spelling formats
    lattice = Lattice()
    lattice.add_bin(["उसने"])
    lattice.add_bin(["चौदह", "14"])
    lattice.add_bin(["किताबें", "किताबे", "पुस्तकें"])
    lattice.add_bin(["खरीदीं", "खरीदी"])
    
    # Scenario: The ASR model predicted a perfectly valid sentence conceptually,
    # but slightly differed in textual choices ("14" instead of "चौदह" and "पुस्तकें" for books).
    model_pred = ["उसने", "14", "पुस्तकें", "खरीदी"]
    
    # 1. Rigid WER calculation
    rigid_errors = sum(1 for p, r in zip(model_pred, rigid_reference) if p != r)
    rigid_wer = rigid_errors / len(rigid_reference)
    
    print(f"Prediction Form : {' '.join(model_pred)}")
    print(f"Rigid Reference : {' '.join(rigid_reference)}")
    print(f"Rigid Match WER : {rigid_wer * 100}%\n")
    
    # 2. Lattice WER calculation
    lat_wer = compute_lattice_wer(lattice, model_pred)
    print(f"Lattice Match WER: {lat_wer * 100}%")
    print("\nConclusion: By evaluating against a sequential Lattice of bins, we reduce the WER.")
    print("This ensures the model is not unfairly penalized for outputting correct alternatives.")

if __name__ == "__main__":
    run_lattice_evaluation()
