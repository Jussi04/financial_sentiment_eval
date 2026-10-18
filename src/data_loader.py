# AI-generated

import os
import pandas as pd
from datasets import load_dataset
from src.config import HF_DATASET_NAME, HF_DATASET_CONFIG, LABEL_MAPPING, PROCESSED_DATA_PATH, set_seeds

def load_and_preprocess_data() -> pd.DataFrame:
    """Lataa Financial Phrasebank -datasetin Hugging Face Datasets -kirjastosta,
    ja esikäsittelee datan."""
    set_seeds()

    # Tarkistetaan, onko data jo ladattu paikallisesti
    if os.path.exists(PROCESSED_DATA_PATH):
        df = pd.read_csv(PROCESSED_DATA_PATH)
        print("\n--- SANITY CHECK (Paikallinen data) ---")
        print(df['true_label'].value_counts())
        return df

    # Ladataan data Hugging Face Datasets -kirjastosta
    try:
           dataset = load_dataset(HF_DATASET_NAME, HF_DATASET_CONFIG, split="train", trust_remote_code=True)
    except Exception as e:
            print(f"Virhe ladattaessa datasettiä Hugging Facesta: {e}")
            raise
    df = dataset.to_pandas()
    df = df.rename(columns={"sentence": "text"})
    df["true_label"] = df["label"].map(LABEL_MAPPING)
    df = df.drop(columns=["label"])

    
    os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)

    print("\n--- SANITY CHECK (Uusi data) ---")
    print("Luokkajakauma:")
    print(df['true_label'].value_counts())
    
    return df