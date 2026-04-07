from src.preprocessing import preprocess_text

def extract_features(text):

    words, sentences = preprocess_text(text)

    word_count = len(words)

    sentence_count = len(sentences)

    vocab_richness = len(set(words)) / word_count if word_count > 0 else 0

    avg_sentence_length = word_count / sentence_count if sentence_count > 0 else 0

    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "vocab_richness": vocab_richness,
        "avg_sentence_length": avg_sentence_length
    }