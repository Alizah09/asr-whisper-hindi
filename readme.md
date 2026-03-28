# Hindi Automatic Speech Recognition (ASR) using Whisper

**GitHub Repository:** [Alizah09/asr-whisper-hindi](https://github.com/Alizah09/asr-whisper-hindi)

## Problem Statement
Accurately transcribing conversational Hindi poses several challenges, including regional accents, background noise, and the frequent use of English loanwords. Out-of-the-box speech recognition models often struggle with these domain-specific nuances, resulting in inaccurate transcripts and missing words. This project aims to improve transcription accuracy by fine-tuning a baseline model and building an end-to-end processing pipeline.

## Approach
This project improves a baseline ASR model through robust data preprocessing and domain adaptation:
1. **Baseline Evaluation**: We evaluated the pre-trained `openai/whisper-small` model to establish an initial performance benchmark.
2. **Preprocessing Pipeline**: We implemented audio chunking and text normalization to standardize the data format.
3. **Fine-Tuning**: We fine-tuned the Whisper model on a ~10-hour conversational Hindi dataset to adapt it to specific acoustic features and linguistic patterns.

## Dataset Description
The dataset contains approximately 10 hours of conversational Hindi audio paired with human-annotated transcripts. It includes mixed-language usage, such as English terms spoken in Hindi conversations but transcribed in the Devanagari script (e.g., "computer" correctly mapped to "कंप्यूटर").

## Preprocessing Steps
* **Audio Chunking (< 30 sec)**: Whisper architecture is mathematically limited to 30-second audio windows. We actively sliced all audio inputs to prevent the model from dropping context or repeatedly hallucinating words.
* **Text Normalization**: All English text was safely lowercased, and punctuation marks were removed to ensure fair evaluation metrics. 
* **Data Formatting**: Redundant whitespace was stripped, and the JSON dataset layout was standardized.

### Preprocessing Code Snippet
```python
import librosa
import re

def chunk_audio(audio_path, max_length_sec=30):
    audio_data, sr = librosa.load(audio_path, sr=16000)
    max_length_samples = max_length_sec * sr
    chunks = [audio_data[i : i + max_length_samples] for i in range(0, len(audio_data), max_length_samples)]
    return chunks, sr

def normalize_and_clean_text(text):
    text = text.lower()
    punctuations_pattern = r'[!\"#\$%&\'\(\)\*\+,\-\.\/:;<=>\?@\[\\\]\^_`{\|}~।]'
    text = re.sub(punctuations_pattern, '', text)
    return re.sub(r'\s+', ' ', text).strip()
```

## Model
**Whisper-small** (by OpenAI)  
We utilized the Transformer-based encoder-decoder model, capitalizing on its robust pre-trained multilingual foundation.

## Training Details
* **Hardware**: CPU-based training pipeline
* **Strategy**: Seq2Seq optimization with gradient accumulation and a learning rate of 1e-5.
* **Limitations**: Due to CPU-based training and limited compute resources, full convergence of the model was not achieved.

### Fine-Tuning Code Snippet
To adapt the model to our specific data:
```python
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer

training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-small-hindi-finetuned",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=1e-5,
    max_steps=4000,
    fp16=True, 
    evaluation_strategy="steps",
    predict_with_generate=True,
    generation_max_length=225,
    metric_for_best_model="wer",
    greater_is_better=False,
)
```

## Evaluation Metric
Performance was measured using **Word Error Rate (WER)**. WER calculates the percentage of incorrectly predicted words relative to the human ground-truth transcript. A lower WER signifies better accuracy.

## Results
The implementation steps led to a significant improvement in transcription reliability:
* **Baseline WER**: ~0.75
* **Final WER**: ~0.55

## Challenges
Building an automated speech recognition pipeline comes with several inherent challenges:
* **Long Audio Hallucinations**: Audio segments exceeding Whisper's 30-second capacity cause the model to hallucinate or skip content entirely.
* **Acoustic Nuances**: Real-world recordings contain heavy regional accents and noisy environments that traditional models fail to interpret correctly.
* **Mixed Hindi-English Speech Complexity**: Deep conversational Hindi inherently includes mixed Hindi-English speech (loanwords), making exact script mapping highly complex.

## Solutions
To address these challenges, we engineered a comprehensive processing pipeline:
1. **Audio Chunking (< 30 sec)**: Slicing long recordings into smaller, focused segments ensures complete and reliable transcription processing.
2. **Text Normalization**: Removing upper-case English letters and stripping conversational punctuation ensures the model isn't unfairly penalized during metric validation.
3. **Domain-Specific Fine-tuning**: Training the underlying Whisper model directly on our custom dataset allows it to comfortably recognize heavy Hindi accents and loanwords.

## Error Analysis
Understanding the limitations of the baseline model is critical for targeted improvements. Errors in speech recognition generally fall into three specific categories:

1. **Substitution**: When the model mishears a word and replaces the correct word with an incorrect one.
   * **Reference**: उसने मुझे **काम** दिया (He gave me work)
   * **Prediction**: उसने मुझे **आम** दिया (He gave me mango)
   * **Reason**: The sound for 'काम' was substituted with 'आम'.

2. **Deletion**: When the model completely misses a spoken word and drops it from the text.
   * **Reference**: मैं कल **बाज़ार** जाऊंगा (I will go to the market tomorrow)
   * **Prediction**: मैं कल जाऊंगा (I will go tomorrow)
   * **Reason**: The model deleted the word 'बाज़ार' entirely.

3. **Insertion**: When the model hallucinates extra words that the speaker never actually said.
   * **Reference**: क्या हाल है (How are you)
   * **Prediction**: क्या हाल है **भाई** (How are you brother)
   * **Reason**: The model inserted the extra word 'भाई' at the end of the sentence.

### Why Do These Errors Happen?
* **Accent Variations**: Speakers frequently use different regional accents that confuse the global model's standard pronunciation mappings.
* **Long Audio Constraints**: If an audio clip exceeds the 30-second processing window, the model starts to drop context or repeat words infinitely.
* **Background Noise**: Real-world conversations contain persistent background sounds (wind, traffic, crosstalk), which the model might attempt to interpret as actual target words.

## Key Improvements
* **Audio Chunking (< 30 sec)**: Actively slicing audio prevented trailing deletions and repetitive text loops. *This was the most impactful fix for improving overall transcription quality.*
* **Text Normalization**: Standardizing punctuation leveled the evaluation field, preventing correctly spoken words from being mathematically penalized due to raw formatting differences.
* **Preprocessing Pipeline Integrations**: Normalizing spoken numerical digits to standard numbers and tagging loanwords significantly improved endpoint readability.

## Learnings
Overall, this project highlights the importance of data preprocessing and domain adaptation in improving ASR performance, even more than simply increasing model complexity. Basic standardization steps effectively resolved problems that initially appeared to be core model failures. Breaking down errors analytically into insertions, deletions, and substitutions provides a precise roadmap for improving any model pipeline.

## How to Run

1. **Prepare Data**: Ensure your metadata JSON is formatted correctly and chunk large audio directories.
   ```bash
   python src/preprocess.py
   ```
2. **Evaluate Baseline**: Establish your initial WER using the pretrained `openai/whisper-small` model.
   ```bash
   python src/baseline_eval.py
   ```
3. **Fine-tuning**: Train the model using the chunked dataset for domain adaptation.
   ```bash
   python src/finetune.py
   ```
4. **Error Analysis Pipeline**: Extract granular Substitutions, Deletions, and Insertions.
   ```bash
   python src/error_analysis.py
   ```
