# AI-generated
import os
import time
import pandas as pd
from src.config import RESULTS_DIR, RANDOM_SEED, set_seeds
from src.data_loader import load_and_preprocess_data
from src.models.finbert import predict_sentiment_finbert
from src.models.gpt_client import predict_sentiment_gpt
from src.evaluation import evaluate_and_save

CHECKPOINT_FILE = os.path.join(RESULTS_DIR, "checkpoint.csv")
SAVE_INTERVAL = 50  # Tallennetaan levylle 50 rivin välein

def main():
    set_seeds()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # VAIHE 1: Datan lataus ja checkpointin hallinta
    IS_TEST_RUN = False  # Vaihda tämä Falseksi, kun 20 rivin testi näyttää hyvältä
    
    if os.path.exists(CHECKPOINT_FILE):
        print(f"\nLadataan aiempi välitallennus: {CHECKPOINT_FILE}")
        df = pd.read_csv(CHECKPOINT_FILE)
    else:
        df = load_and_preprocess_data()
        
        if IS_TEST_RUN:
            df = df.sample(n=20, random_state=RANDOM_SEED).reset_index(drop=True)
            print(f"\n[HUOM] Ajetaan pientestaus {len(df)} rivillä promptin varmistamiseksi.")
        else:
            # KANDIAJO: Satunnainen 1000 rivin otos
            df = df.sample(n=1000, random_state=RANDOM_SEED).reset_index(drop=True)
            print(f"\nLuotu uusi tutkimusdatasetti ({len(df)} riviä) ja välitallennus alustettu.")
            
        # Alustetaan ennustesarakkeet tyhjillä arvoilla
        df["finbert_pred"] = None
        df["gpt_pred"] = None
        df.to_csv(CHECKPOINT_FILE, index=False)

    
    # VAIHE 2: FinBERTin testaus (Jatkettava)
    print("\n--- Käynnistetään FinBERT luokittelu ---")
    finbert_missing = df["finbert_pred"].isna()
        
    if finbert_missing.any():
        start_time_finbert = time.time()  # Ajanotto alkaa
        
        for index in df[finbert_missing].index:
            print(f"FinBERT: Rivi {index + 1}/{len(df)}", end="\r")
            df.at[index, "finbert_pred"] = predict_sentiment_finbert(df.at[index, "text"])
            
            # Välitallennus n rivin välein
            if (index + 1) % SAVE_INTERVAL == 0:
                df.to_csv(CHECKPOINT_FILE, index=False)
                    
        # Lopullinen tallennus silmukan jälkeen
        df.to_csv(CHECKPOINT_FILE, index=False)
        elapsed_time_finbert = time.time() - start_time_finbert  # Ajanotto päättyy
            
        print(f"\nFinBERT tulokset valmiit ja tallennettu.")
        print(f"FinBERT Suoritusaika: {elapsed_time_finbert:.2f} sekuntia")
            
        # Tallennetaan FinBERTin metatiedot tiedostoon
        with open(os.path.join(RESULTS_DIR, "finbert_run_stats.txt"), "w") as f:
            f.write(f"FinBERT Suoritusaika: {elapsed_time_finbert:.2f} sekuntia\n")
                
    else:
        print("FinBERT on jo ajettu kokonaan, ohitetaan.")

    # VAIHE 3: GPT-mallin testaus (Jatkettava)
    print("\n--- Käynnistetään GPT-4o-mini luokittelu ---")
    # Etsitään indeksit, joilta puuttuu GPT:n ennuste
    gpt_missing = df["gpt_pred"].isna()
    
    if gpt_missing.any():
        total_tokens = 0
        start_time = time.time()
        
        for index in df[gpt_missing].index:
            print(f"GPT: Rivi {index + 1}/{len(df)}", end="\r")
            label, tokens = predict_sentiment_gpt(df.at[index, "text"])
            df.at[index, "gpt_pred"] = label
            total_tokens += tokens
            
            # Välitallennus n rivin välein
            if (index + 1) % SAVE_INTERVAL == 0:
                df.to_csv(CHECKPOINT_FILE, index=False)
                
        # Lopullinen tallennus silmukan jälkeen
        df.to_csv(CHECKPOINT_FILE, index=False)
        elapsed_time = time.time() - start_time
        
        # Tallennetaan ajon metatiedot tiedostoon kandia varten
        with open(os.path.join(RESULTS_DIR, "gpt_run_stats.txt"), "w") as f:
            f.write(f"GPT Suoritusaika: {elapsed_time:.2f} sekuntia\n")
            f.write(f"GPT Tokenit: {total_tokens}\n")
            f.write(f"GPT Arvioitu hinta: ${(total_tokens / 1_000_000) * 0.15:.5f}\n")
        
        print(f"\nGPT tulokset valmiit ja tallennettu.")
        print(f"GPT Uusien kutsujen suoritusaika: {elapsed_time:.2f} sekuntia")
        print(f"GPT Uudet tokenit: {total_tokens}")
        print(f"GPT Arvioitu hinta uusista kutsuista: ${(total_tokens / 1_000_000) * 0.15:.5f}")
    else:
        print("GPT on jo ajettu kokonaan, ohitetaan.")

    # VAIHE 4: Evaluaatio
    print("\n--- Aloitetaan metriikoiden laskenta ---")
    true_labels = df["true_label"].tolist()
    evaluate_and_save(true_labels, df["finbert_pred"].tolist(), "finbert")
    evaluate_and_save(true_labels, df["gpt_pred"].tolist(), "gpt-4o-mini")

if __name__ == "__main__":
    main()