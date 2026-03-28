"""
Question 2: Script to isolate and classify substitution, deletion, and insertion metrics.
"""
from utils import compute_wer, normalize_text

def analyze_errors(predictions, references):
    """Categorizes errors broadly into distinct buckets alongside generic WER."""
    print("--- Error Analysis Report ---")
    wer = compute_wer(references, predictions)
    print(f"Overall WER: {wer * 100:.2f}%\n")
    
    for ref, pred in zip(references, predictions):
        ref_words = ref.split()
        pred_words = pred.split()
        
        print(f"Reference : {ref}")
        print(f"Prediction: {pred}")
        
        if len(pred_words) < len(ref_words):
            print("Error Category: Deletion Detected")
        elif len(pred_words) > len(ref_words):
            print("Error Category: Insertion Detected")
        elif ref != pred:
            print("Error Category: Substitution Detected")
        else:
            print("Status: Accurate Transcript")
        print("-" * 35)

if __name__ == "__main__":
    refs = ["उसने मेरा काम किया", "आज छुट्टी है"]
    preds = ["उसने मेरा आम किया", "आज छुट्टी है भाई"]
    analyze_errors([normalize_text(p) for p in preds], [normalize_text(r) for r in refs])
