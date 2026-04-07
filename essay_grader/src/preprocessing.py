import spacy

nlp = spacy.load("en_core_web_sm")

def preprocess_text(text):

    doc = nlp(text)

    words = [token.text for token in doc if token.is_alpha]

    sentences = list(doc.sents)

    return words, sentences