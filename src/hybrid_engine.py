import os
import re
import pandas as pd
import nltk
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer
from sentence_transformers import SentenceTransformer, util

# Ensure NLTK resources are available
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('omw-1.4', quiet=True)

lemmatizer = WordNetLemmatizer()

# --- CONSTANTS ---
RASA_ORDER = [
    "shringara", "hasya", "karuna", "raudra", "veera",
    "bhayanaka", "bibhatsa", "adbhuta", "shanta"
]

MODIFIERS = {"very": 1.5, "extremely": 2.0, "deeply": 1.5, "intensely": 1.8, "slightly": 0.5, "somewhat": 0.7, "little": 0.6, "bit": 0.6}
NEGATORS = ["not", "no", "never", "neither", "nor"]

RASA_KNOWLEDGE_BASE = {
    "Shringara": {"definition": "The sentiment of love, romance, and aesthetic beauty...", "markers": "Attraction, longing..."},
    "Hasya": {"definition": "The sentiment of comic relief, laughter, and mirth...", "markers": "Sarcasm, irony, jokes..."},
    "Karuna": {"definition": "The sentiment of pathos, compassion, and grief...", "markers": "Weeping, lamentation..."},
    "Raudra": {"definition": "The sentiment of fury and intense wrath...", "markers": "Anger, revenge..."},
    "Veera": {"definition": "The sentiment of heroism, valor, and righteous energy...", "markers": "Bravery, courage..."},
    "Bhayanaka": {"definition": "The sentiment of horror and terror...", "markers": "Fear, panic..."},
    "Bibhatsa": {"definition": "The sentiment of disgust, loathing, and aversion...", "markers": "Revulsion, spitting..."},
    "Adbhuta": {"definition": "The sentiment of wonder and amazement...", "markers": "Surprise, awe..."},
    "Shanta": {"definition": "The sentiment of peace, tranquility, and spiritual detachment...", "markers": "Calmness, silence..."}
}

# --- INITIALIZE MODELS & DATA ---
print("Loading Hybrid Engine Models...")
semantic_brain = SentenceTransformer('all-MiniLM-L6-v2')

# Create Master Vectors
rasa_names = list(RASA_KNOWLEDGE_BASE.keys())
definition_texts = [
    f"{data['definition']} Key elements include: {data['markers']}" for data in RASA_KNOWLEDGE_BASE.values()
]
rasa_master_vectors = semantic_brain.encode(definition_texts, convert_to_tensor=True)

# Load Keyword Lexicon
CSV_PATH = 'data/added_keywords.csv' # Adjust path as needed
df = pd.read_csv(CSV_PATH)
emotion_keywords = {}

for _, row in df.iterrows():
    emotion = row["Emotion"].lower().strip()
    # Format keyword strictness rule applied during load
    keyword = str(row["Keyword"]).lower().strip().replace('-', '')
    weight = row["Weight"]
    emotion_keywords.setdefault(emotion, {})[keyword] = weight

# --- CORE FUNCTIONS ---
def get_wordnet_pos(word: str) -> str:
    tag = nltk.pos_tag([word])[0][1][0].upper()
    tag_dict = {"J": wordnet.ADJ, "N": wordnet.NOUN, "V": wordnet.VERB, "R": wordnet.ADV}
    return tag_dict.get(tag, wordnet.NOUN)

def preprocess(text: str) -> list:
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    tokens = nltk.word_tokenize(text)
    return [lemmatizer.lemmatize(w, get_wordnet_pos(w)) for w in tokens]

def get_emotion_vector(sentence: str) -> dict:
    tokens = preprocess(sentence)
    
    # 1. Lexical Amplification
    rasa_vector = {rasa: 0.0 for rasa in RASA_ORDER}
    for j in range(len(tokens)):
        word = tokens[j]
        for rasa in RASA_ORDER:
            if rasa in emotion_keywords and word in emotion_keywords[rasa]:
                base_weight = emotion_keywords[rasa][word]
                final_weight = base_weight
                if j > 0:
                    prev = tokens[j-1]
                    if prev in MODIFIERS:
                        final_weight = base_weight * MODIFIERS[prev]
                    elif prev in NEGATORS:
                        final_weight = base_weight * -0.5
                rasa_vector[rasa] = round(rasa_vector[rasa] + final_weight, 4)
                break

    total_kw_score = sum(rasa_vector.values())
    if total_kw_score > 0:
        rasa_vector = {k: round(v / total_kw_score, 4) for k, v in rasa_vector.items()}

    # 2. Semantic Anchoring
    query_vec = semantic_brain.encode(sentence, convert_to_tensor=True)
    cosine_scores = util.cos_sim(query_vec, rasa_master_vectors)[0]
    intent_scores = {rasa_names[i].lower(): max(0.0, float(cosine_scores[i])) for i in range(len(rasa_names))}
    
    total_sem_score = sum(intent_scores.values())
    if total_sem_score > 0:
        intent_scores = {k: round(v / total_sem_score, 4) for k, v in intent_scores.items()}

    # 3. Fusion
    alpha = 0.3
    fusion_vector = {}
    for rasa in RASA_ORDER:
        kw_val = rasa_vector.get(rasa, 0.0)
        sem_val = intent_scores.get(rasa, 0.0)
        fusion_vector[rasa] = round((alpha * kw_val) + ((1 - alpha) * sem_val), 4)

    return {"text": sentence, "fusion_emotion_vector": fusion_vector}