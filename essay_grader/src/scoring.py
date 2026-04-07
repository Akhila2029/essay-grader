def calculate_nlp_score(features, topic_similarity):

    score = 0

    # word count quality
    if 200 <= features["word_count"] <= 600:
        score += 5

    # vocabulary richness
    if features["vocab_richness"] > 0.4:
        score += 5

    # sentence complexity
    if features["avg_sentence_length"] > 12:
        score += 5

    # topic relevance
    if topic_similarity > 0.5:
        score += 5

    # penalty for off-topic essay
    if topic_similarity < 0.3:
        score -= 5

    return max(score, 0)