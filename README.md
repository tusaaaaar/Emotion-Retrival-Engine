# MANAS: Culturally Grounded CBT Architecture

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Pinecone](https://img.shields.io/badge/Pinecone-Vector_DB-lightgrey)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![SQLite](https://img.shields.io/badge/SQLite-Episodic_Memory-blue)
![Gradio](https://img.shields.io/badge/Gradio-UI-orange)

## 📌 Overview
Most digital mental health tools fail because they treat human emotion as a text-prediction problem. **This architecture** treats emotion as a mathematical coordinate. 

While standard Large Language Models (LLMs) attempt to simulate empathy, they frequently suffer from "sycophancy" (inappropriately reinforcing negative thought loops) and toxic positivity because their underlying 384-dimensional embeddings capture linguistic noise rather than pure feeling. 

**The Core Engine:** This system solves the sycophancy problem by introducing a custom **Hybrid Lexical and Semantic Engine**. Instead of relying on standard internet embeddings, the pipeline performs a targeted dimensionality transformation—mathematically compressing raw user distress down into a strict **9-Dimensional Emotion Vector Space** based on the ancient *Navarasa* psychological framework. 

By calculating the exact geometric coordinates of a user's emotional state, the architecture deterministically retrieves culturally grounded Cognitive Behavioral Therapy (CBT) reframes from a highly verified classical corpus (17,887 text vectors). It replaces the hollow probability of a chatbot with the verifiable endurance of classical wisdom.

## 🏗️ System Architecture
The pipeline orchestrates multiple interacting subsystems to ensure strict psychological safety and cultural accuracy:

1. **Data Ingestion (`src/data_ingestion.py`):** Cleans, deduplicates, and vectorizes the verified IIT Kanpur Ramayana Corpus.
2. **Hybrid Engine (`src/hybrid_engine.py`):** Bypasses standard 384D internet embeddings. Utilizes targeted dimensionality transformation (Semantic Anchoring combined with Lexical Amplifiers) to map text down to a strict **9-Dimensional Emotion Vector Space** based on the *Navarasa* framework.
3. **Database Separation of Concerns:**
   * **Semantic Memory (`src/vector_db.py`):** Uses Pinecone for KNN Cosine Similarity to measure the "emotional direction" of a user's distress.
   * **Episodic Memory (`src/memory.py`):** Uses SQLite to log UI chat history, supporting future multi-turn conversational state management.
4. **Empathetic Synthesis (`src/llm_synth.py`):** Retrieved factual Shlokas are injected into a Small Language Model (**Qwen 2B**) bound by strict CBT prompt guardrails to reframe cognitive distortions without hallucination.

## 📂 Repository Structure
```text
MANAS/
├── src/
│   ├── data_ingestion.py   # ETL and batch Pinecone uploading
│   ├── hybrid_engine.py    # 9D Navarasa mathematical mapping
│   ├── vector_db.py        # Semantic search logic
│   ├── memory.py           # SQLite state-management logic
│   └── llm_synth.py        # Qwen 2B generation and guardrails
├── data/
│   ├── added_keywords.csv
│   └── clean_ramayana_shlokas_full.csv
├── app.py                  # Gradio Interface Orchestrator
├── requirements.txt        # Dependencies
└── .gitignore
