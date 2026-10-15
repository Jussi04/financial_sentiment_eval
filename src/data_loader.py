# AI-generated
import os
import pandas as pd
from datasets import load_dataset
from src.config import (
    HF_DATASET_NAME, 
    HF_DATASET_CONFIG, 
    LABEL_MAPPING, 
    PROCESSED_DATA_PATH, 
    set_seeds
)

def load_and_preprocess_data() -> pd.DataFrame:
    """
    Lataa tekstiaineiston HF:stä, esikäsittelee sen ja tallentaa välimuistiin.
    Palauttaa Pandas DataFramen.
    """
    set_seeds()
    
    # Tarkistetaan löytyykö valmiiksi käsitelty data lokaalisti
    if os.path.exists(PROCESSED_DATA_PATH):
        print(f"Ladataan paikallinen data: {PROCESSED_DATA_PATH}")
        return pd.read_csv(PROCESSED_DATA_PATH)
    
    print("Ladataan data Hugging Facesta...")
    dataset = load_dataset(HF_DATASET_NAME, HF_DATASET_CONFIG, split="train")
    df = dataset.to_pandas()
    
    # Nimetään sarakkeet loogisesti ja mapataan labelit
    df = df.rename(columns={"sentence": "text"})
    df["true_label"] = df["label"].map(LABEL_MAPPING)
    
    # Pudotetaan alkuperäinen numeerinen label sekaannusten välttämiseksi
    df = df.drop(columns=["label"])
    
    # Luodaan kansiorakenne jos puuttuu ja tallennetaan
    os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    
    print(f"Data tallennettu lokaalisti: {PROCESSED_DATA_PATH}")
    return df