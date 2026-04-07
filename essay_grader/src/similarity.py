from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# load transformer model
model = SentenceTransformer("all-MiniLM-L6-v2")

def compute_topic_similarity(topic, essay):

    embeddings = model.encode([topic, essay])

    topic_vector = embeddings[0]
    essay_vector = embeddings[1]

    similarity = cosine_similarity(
        [topic_vector],
        [essay_vector]
    )[0][0]

    return similarity