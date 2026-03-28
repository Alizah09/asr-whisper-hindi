# Hindi Automatic Speech Recognition (ASR) using Whisper

## Problem Statement
Accurately transcribing conversational Hindi poses several challenges, including regional accents, background noise, and the frequent use of English loanwords. Out-of-the-box speech recognition models often struggle with these domain-specific nuances, resulting in inaccurate transcripts and missing words.

## Approach
This project focuses on improving a baseline ASR model through robust data preprocessing and domain adaptation:
1. **Baseline Evaluation**: We evaluated the pre-trained `openai/whisper-small` model to establish an initial performance benchmark.
2. **Preprocessing Pipeline**: We implemented audio chunking and text normalization to standardise the data format.
3. **Fine-tuning**: We fine-tuned the Whisper model on a ~10-hour conversational Hindi dataset to adapt the model to specific acoustic features and linguistics.

## Dataset Description
The dataset contains approximately 10 hours of conversational Hindi audio paired with human-annotated transcripts. It includes mixed-language usage, such as English terms spoken in Hindi conversations but transcribed in the Devanagari script (e.g., "computer" mapped precisely to "कंप्यूटर").

## Preprocessing Steps
* **Audio Chunking (< 30 sec)**: Whisper architecture is limited to 30-second audio windows. We actively sliced all audio inputs to prevent the model from dropping context or repeatedly hallucinating words. Audio chunking was the most impactful fix for improving transcription quality.
* **Text Normalization**: All English text was safely lowercased, and punctuation marks were removed to ensure fair evaluation metrics. 
* **Data Formatting**: Redundant whitespace was stripped, and the JSON dataset was standardized.

## Model
**Whisper-small** (by OpenAI) 
We utilised the Transformer-based encoder-decoder model, capitalising on its robust pre-trained multilingual foundation.

## Training Details
* **Hardware**: CPU-based training
* **Strategy**: Seq2Seq optimization with gradient accumulation and safe learning rates (1e-5).
* **Limitations**: Due to CPU-based training and limited compute resources, full convergence of the model was not achieved.

## Evaluation Metric
Performance was measured using **Word Error Rate (WER)**. WER calculates the percentage of incorrectly predicted words (Substitutions, Deletions, and Insertions) relative to the human ground-truth transcript. A lower WER signifies better accuracy.

## Results
* **Baseline WER**: ~0.75
* **Final WER**: ~0.55

## Key Improvements
1. **Audio Chunking (< 30 sec)**: Slicing the audio clips prevented trailing deletions and repeating text.
2. **Text Normalization**: Normalizing punctuation levelled the evaluation field, preventing correct words from being falsely penalized due to minimal formatting differences.
3. **Pipeline Integrations**: Normalizing numerical digits and accurately tagging English Devanagari loanwords drastically improved domain readability. 

## Learnings
Overall, this project highlights the importance of data preprocessing and domain adaptation in improving ASR performance, even more than increasing model complexity. Basic standardization steps effectively resolved problems that initially appeared to be core model failures.

## How to Run

1. **Prepare Data**  
   Ensure your metadata JSON is formatted correctly and chunk large audio formats.
   ```bash
   python src/preprocess.py
   ```

2. **Evaluate Baseline**  
   Establish your initial WER using the pretrained model.
   ```bash
   python src/baseline_eval.py
   ```

3. **Fine-tuning**  
   Train the model using the chunked dataset for domain adaptation.
   ```bash
   python src/finetune.py
   ```

4. **Error Pipeline**  
   Clean raw text predictions accurately using our NLP pipelines.
   ```bash
   python src/q2_pipeline.py
   ```
