"""
q2_pipeline.py - Cleanup Pipeline for ASR Output

This script handles:
1. Number Normalization: Converts spoken Hindi number words to digits.
2. English Word Detection: Tags English loanwords written in Devanagari script.
"""

import re

# 1. Number Normalization
# Dictionary of basic Hindi numbers
HINDI_NUMBERS = {
    "शून्य": 0, "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5,
    "छह": 6, "छै": 6, "सात": 7, "आठ": 8, "नौ": 9, "दस": 10,
    "ग्यारह": 11, "बारह": 12, "तेरह": 13, "चौदह": 14, "पंद्रह": 15,
    "सौ": 100, "हज़ार": 1000, "हजार": 1000, "लाख": 100000, "करोड़": 10000000
}

# Idioms/Phrases to EXCLUDE from normalization (using judgment calls)
IDIOMS_EXCEPTIONS = [
    "दो-चार",     # "दो-चार बातें" (2-4 things / a few things)
    "नौ दो ग्यारह", # Flee away
    "एक ना एक",   # One or another
    "बीसियों"     # Scores of
]

def normalize_numbers(text: str) -> str:
    """
    Convert Hindi number words to digits, skipping idiomatic phrases.
    """
    # Protect idioms by temporarily replacing them with special placeholder tokens
    protected = {}
    for i, idiom in enumerate(IDIOMS_EXCEPTIONS):
        token = f"__IDIOM_{i}__"
        if idiom in text:
            text = text.replace(idiom, token)
            protected[token] = idiom

    words = text.split()
    normalized_words = []
    
    i = 0
    while i < len(words):
        word = words[i]
        
        # Super simplified compound number handling (e.g. तीन सौ -> 300)
        if word in HINDI_NUMBERS:
            value = HINDI_NUMBERS[word]
            
            # Check for multipliers like "सौ" (hundred), "हज़ार" (thousand)
            if i + 1 < len(words) and words[i + 1] in ["सौ", "हज़ार", "हजार", "लाख", "करोड़"]:
                multiplier = HINDI_NUMBERS[words[i + 1]]
                value = value * multiplier
                i += 1 # skip multiplier word
            
            normalized_words.append(str(value))
        else:
            normalized_words.append(word)
        i += 1

    result = " ".join(normalized_words)

    # Restore idioms back to text
    for token, idiom in protected.items():
        result = result.replace(token, idiom)

    return result


# 2. English Word Detection
# A simplified associative dictionary of common English loanwords found in Hindi/Devanagari
COMMON_ENGLISH_LOANWORDS = {
    "इंटरव्यू", "जॉब", "प्रॉब्लम", "सॉल्व", "कंप्यूटर", "स्कूल", "कॉलेज", 
    "टाइम", "फ्री", "टेंशन", "नंबर", "चेक", "टेस्ट", "मैसेज", "कॉल"
}

def detect_english_words(text: str) -> str:
    """
    Identifies English loanwords written in Devanagari and tags them with [EN] [/EN].
    """
    words = text.split()
    tagged_words = []
    
    for word in words:
        # Clean word from punctuation for checking
        clean_word = re.sub(r'[^\w\s]', '', word)
        
        # Check against dictionary of loanwords
        if clean_word in COMMON_ENGLISH_LOANWORDS:
            # Tag the word, keeping original punctuation around it intact
            tagged_word = word.replace(clean_word, f"[EN]{clean_word}[/EN]")
            tagged_words.append(tagged_word)
        else:
            tagged_words.append(word)
            
    return " ".join(tagged_words)


def test_pipeline():
    print("--- Number Normalization ---")
    examples = [
        "मेरे पास दो कार हैं",
        "मुझे तीन सौ रुपये चाहिए",
        "कस्बे में दस हज़ार लोग हैं"
    ]
    edge_cases = [
        "हमें दो-चार बातें करनी हैं",
        "वह नौ दो ग्यारह हो गया"
    ]
    
    for ex in examples:
        print(f"Original: {ex}\nNormalised: {normalize_numbers(ex)}\n")
        
    print("Edge Cases:")
    for ex in edge_cases:
        print(f"Original  : {ex}\nNormalised: {normalize_numbers(ex)}")
        print("Reasoning : Idioms protected to preserve structural meaning.\n")


    print("--- English Word Detection ---")
    eng_examples = [
        "मेरा इंटरव्यू बहुत अच्छा गया और मुझे जॉब मिल गई",
        "ये प्रॉब्लम सॉल्व नहीं हो रहा"
    ]
    for ex in eng_examples:
        print(f"Original: {ex}\nTagged  : {detect_english_words(ex)}\n")

if __name__ == "__main__":
    test_pipeline()
