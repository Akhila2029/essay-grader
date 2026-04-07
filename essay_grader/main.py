from src.load_data import load_dataset
from src.nlp_features import extract_features
from src.similarity import compute_topic_similarity
from src.scoring import calculate_nlp_score
from src.llm_evaluator import evaluate_essay_llm

import pandas as pd

# Load dataset
df = load_dataset()

results = []

# Evaluate first 5 essays
for index, row in df.head(5).iterrows():

    topic = row["topic"]
    essay = row["essay"]
    human_score = row["human_score"]

    print(f"\nEvaluating Essay {index+1}...\n")

    # NLP Feature extraction
    features = extract_features(essay)

    # Semantic similarity between topic and essay
    topic_similarity = compute_topic_similarity(topic, essay)

    # NLP scoring
    nlp_score = calculate_nlp_score(features, topic_similarity)

    # LLM evaluation
    llm_feedback = evaluate_essay_llm(topic, essay)

    results.append({
        "topic": topic,
        "human_score": human_score,
        "nlp_score": nlp_score,
        "topic_similarity": topic_similarity,
        "llm_feedback": llm_feedback
    })


results_df = pd.DataFrame(results)

print("\nFinal Results:\n")
print(results_df)

# Save results
results_df.to_csv("outputs/results_llm.csv", index=False)

print("\nResults saved to outputs/results_llm.csv")