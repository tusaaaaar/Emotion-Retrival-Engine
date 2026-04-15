import os
import pandas as pd
from tqdm import tqdm
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

# We import your hybrid engine to generate vectors during ingestion!
from hybrid_engine import get_emotion_vector, RASA_ORDER

load_dotenv()

# --- 1. DATA CLEANING ---
def clean_and_prep_data(raw_csv_path: str) -> pd.DataFrame:
    print("Loading raw CSV data...")
    df_raw = pd.read_csv(raw_csv_path)
    
    # Drop rows with missing explanations
    df_clean = df_raw.dropna(subset=['explanation'])
    df_clean = df_clean[df_clean['explanation'].astype(str).str.strip() != '']
    
    # Rename and deduplicate
    df_clean = df_clean.rename(columns={'explanation': 'English_Translation'})
    df_deduped = df_clean.drop_duplicates(subset=['English_Translation'], keep='first')
    
    print(f"Cleaned data: {len(df_raw)} -> {len(df_deduped)} Shlokas.")
    return df_deduped

# --- 2. PINECONE INGESTION ---
def push_to_pinecone(df: pd.DataFrame, index_name: str = "ramayan-all-shlokas"):
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    
    if index_name not in pc.list_indexes().names():
        print(f"Creating new Pinecone index: {index_name}")
        pc.create_index(
            name=index_name,
            dimension=9, 
            metric='cosine',
            spec=ServerlessSpec(cloud='aws', region='us-east-1')
        )
    
    index = pc.Index(index_name)
    BATCH_SIZE = 100
    upload_batch = []
    
    print(f"Starting batch vectorization and ingestion for {len(df)} Shlokas...")
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        try:
            text = str(row['English_Translation']).strip()
            if not text or text.lower() == 'nan':
                continue
                
            # Generate the 9D Emotion Vector
            result = get_emotion_vector(text)
            fusion_dict = result['fusion_emotion_vector']
            vector_values = [float(fusion_dict[rasa]) for rasa in RASA_ORDER]
            
            # Neutrality fallback
            if sum(vector_values) == 0.0:
                vector_values[8] = 0.0001 
                
            metadata = {
                "Translation": text,
                "Sanskrit_Text": str(row.get('shloka_text', '')),
                "Kanda": str(row.get('kanda', 'Unknown')).capitalize(),
                "Sarga": str(row.get('sarga', '?')),
                "Shloka": str(row.get('shloka', '?'))
            }
            
            upload_batch.append((f"shloka_full_{idx}", vector_values, metadata))
            
            if len(upload_batch) >= BATCH_SIZE:
                index.upsert(vectors=upload_batch)
                upload_batch = [] 
                
        except Exception as e:
            print(f"Error at index {idx}: {e}")
            continue

    if upload_batch:
        index.upsert(vectors=upload_batch)
    print("✅ Full Dataset Ingestion Complete!")

if __name__ == "__main__":
    # Point this to your raw dataset
    raw_data_path = "../data/Valmiki_Ramayan_Shlokas.csv" 
    
    # Run the pipeline
    clean_df = clean_and_prep_data(raw_data_path)
    push_to_pinecone(clean_df)