# MANAS: Culturally Grounded CBT Architecture

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Pinecone](https://img.shields.io/badge/Pinecone-Vector_DB-lightgrey)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![SQLite](https://img.shields.io/badge/SQLite-Episodic_Memory-blue)
![Gradio](https://img.shields.io/badge/Gradio-UI-orange)

## 📌 Overview
**MANAS** (Sanskrit for "the mind" or "sensory processor") is a deterministic Retrieval-Augmented Generation (RAG) architecture designed to bridge modern Cognitive Behavioral Therapy (CBT) with ancient cultural wisdom. 

Standard Large Language Models (LLMs) often struggle with complex emotional nuance, defaulting to generic advice and suffering from "sycophancy" (inappropriately reinforcing negative loops). MANAS solves this by replacing simulated empathy with deterministic, culturally grounded wisdom mathematically extracted from the 17,887 Shlokas of the Valmiki Ramayana.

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