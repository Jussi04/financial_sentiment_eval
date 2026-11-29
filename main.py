# AI-generated
import os
import time
import pandas as pd
from src.config import RESULTS_DIR, SEEDS
from src.data_loader import load_and_preprocess_data
from src.models.finbert import predict_sentiment_finbert
from src.models.gpt_client import predict_sentiment_gpt
from src.evaluation import evaluate_and_save

SAVE_INTERVAL = 50
IS_TEST_RUN = False  # Pidä tämä ensin True, niin ohjelma testaa putken 20 rivillä per siemen!
SAMPLE_SIZE = 20 if IS_TEST_RUN else 1000

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Ladataan datasetti kerran muistiin
    original_df = load_and_preprocess_data()
    print(f"\nAlkuperäinen datasetti ladattu: {len(original_df)} riviä.")
    print(f"Testiajo päällä: {IS_TEST_RUN} (Otoskoko: {SAMPLE_SIZE} riviä)")
    
    for current_seed in SEEDS:
        print(f"\n{'='*50}")
        print(f" ALOITETAAN AJO SIEMENLUVULLA: {current_seed}")
        print(f"{'='*50}")
        
        # Luodaan tälle siemenluvulle oma tuloskansio
        seed_dir = os.path.join(RESULTS_DIR, f"seed_{current_seed}")
        os.makedirs(seed_dir, exist_ok=True)
        checkpoint_file = os.path.join(seed_dir, "checkpoint.csv")
        
        # VAIHE 1: Datan otanta ja checkpoint
        if os.path.exists(checkpoint_file):
            print(f"Ladataan aiempi välitallennus: {checkpoint_file}")
            df = pd.read_csv(checkpoint_file)
        else:
            df = original_df.sample(n=SAMPLE_SIZE, random_state=current_seed).reset_index(drop=True)
            df["finbert_pred"] = None
            df["gpt_zero_pred"] = None
            df["gpt_few_pred"] = None
            df.to_csv(checkpoint_file, index=False)
            print(f"Luotu uusi satunnaisotos ja välitallennus alustettu.")

        # VAIHE 2: FinBERT
        print("\n--- Käynnistetään FinBERT ---")
        finbert_missing = df["finbert_pred"].isna()
        if finbert_missing.any():
            start_time = time.time()
            for index in df[finbert_missing].index:
                print(f"FinBERT: Rivi {index + 1}/{len(df)}", end="\r")
                df.at[index, "finbert_pred"] = predict_sentiment_finbert(df.at[index, "text"])
                if (index + 1) % SAVE_INTERVAL == 0:
                    df.to_csv(checkpoint_file, index=False)
            df.to_csv(checkpoint_file, index=False)
            elapsed = time.time() - start_time
            with open(os.path.join(seed_dir, "finbert_stats.txt"), "w") as f:
                f.write(f"Suoritusaika: {elapsed:.2f} s\n")
            print(f"\nFinBERT valmis ({elapsed:.2f} s).")
        else:
            print("FinBERT on jo ajettu kokonaan, ohitetaan.")

        # VAIHE 3: GPT Zero-Shot
        print("\n--- Käynnistetään GPT (Zero-Shot) ---")
        gpt_zero_missing = df["gpt_zero_pred"].isna()
        if gpt_zero_missing.any():
            total_tokens = 0
            start_time = time.time()
            for index in df[gpt_zero_missing].index:
                print(f"GPT Zero: Rivi {index + 1}/{len(df)}", end="\r")
                label, tokens = predict_sentiment_gpt(df.at[index, "text"], use_few_shot=False, seed=current_seed)
                df.at[index, "gpt_zero_pred"] = label
                total_tokens += tokens
                if (index + 1) % SAVE_INTERVAL == 0:
                    df.to_csv(checkpoint_file, index=False)
            df.to_csv(checkpoint_file, index=False)
            elapsed = time.time() - start_time
            with open(os.path.join(seed_dir, "gpt_zero_stats.txt"), "w") as f:
                f.write(f"Suoritusaika: {elapsed:.2f} s\nTokenit: {total_tokens}\nHinta-arvio: ${(total_tokens/1000000)*0.15:.5f}\n")
            print(f"\nGPT Zero-Shot valmis ({elapsed:.2f} s).")
        else:
            print("GPT Zero-Shot on jo ajettu kokonaan, ohitetaan.")

        # VAIHE 4: GPT Few-Shot
        print("\n--- Käynnistetään GPT (Few-Shot) ---")
        gpt_few_missing = df["gpt_few_pred"].isna()
        if gpt_few_missing.any():
            total_tokens = 0
            start_time = time.time()
            for index in df[gpt_few_missing].index:
                print(f"GPT Few: Rivi {index + 1}/{len(df)}", end="\r")
                label, tokens = predict_sentiment_gpt(df.at[index, "text"], use_few_shot=True, seed=current_seed)
                df.at[index, "gpt_few_pred"] = label
                total_tokens += tokens
                if (index + 1) % SAVE_INTERVAL == 0:
                    df.to_csv(checkpoint_file, index=False)
            df.to_csv(checkpoint_file, index=False)
            elapsed = time.time() - start_time
            with open(os.path.join(seed_dir, "gpt_few_stats.txt"), "w") as f:
                f.write(f"Suoritusaika: {elapsed:.2f} s\nTokenit: {total_tokens}\nHinta-arvio: ${(total_tokens/1000000)*0.15:.5f}\n")
            print(f"\nGPT Few-Shot valmis ({elapsed:.2f} s).")
        else:
            print("GPT Few-Shot on jo ajettu kokonaan, ohitetaan.")

        # VAIHE 5: Evaluaatio
        print("\n--- Lasketaan metriikat ---")
        true_labels = df["true_label"].tolist()
        
        # Annetaan malleille uniikit nimet, jotta matriisit (.png) eivät ylikirjoita toisiaan
        evaluate_and_save(true_labels, df["finbert_pred"].tolist(), f"seed_{current_seed}_finbert")
        evaluate_and_save(true_labels, df["gpt_zero_pred"].tolist(), f"seed_{current_seed}_gpt_zero")
        evaluate_and_save(true_labels, df["gpt_few_pred"].tolist(), f"seed_{current_seed}_gpt_few")

if __name__ == "__main__":
    main()