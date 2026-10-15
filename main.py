# AI-generated
import os
import pandas as pd
from src.config import RESULTS_DIR, RANDOM_SEED, set_seeds
from src.data_loader import load_and_preprocess_data
from src.models.finbert import predict_sentiment_finbert
from src.models.gpt_client import predict_sentiment_gpt
from src.evaluation import evaluate_and_save

def main():
    set_seeds()
    
    # 1. Lataa data
    df = load_and_preprocess_data()
    
    # ARKKITEHTUURIVALINTA (Kehitys/Testaus): 
    # Otetaan satunnainen 50 rivin otos testaukseen, jotta API-kustannukset/viiveet 
    # pysyvät pieninä koodia testatessa. Kun olet valmis oikeaan ajoon, kommentoi tämä rivi pois.
    df = df.sample(n=50, random_state=RANDOM_SEED).reset_index(drop=True)
    
    print(f"\nAloitetaan luokittelu {len(df)} riville...")
    
    finbert_preds = []
    gpt_preds = []
    
    # 2. Ajetaan tekstit mallien läpi
    for index, row in df.iterrows():
        text = row["text"]
        print(f"Käsitellään rivi {index + 1}/{len(df)}...", end="\r")
        
        finbert_preds.append(predict_sentiment_finbert(text))
        gpt_preds.append(predict_sentiment_gpt(text))
        
    print("\nLuokittelu valmis. Siirrytään evaluaatioon.")
    
    # 3. Lisätään ennusteet DataFrameen tulosten tarkastelua varten
    df["pred_finbert"] = finbert_preds
    df["pred_gpt"] = gpt_preds
    df.to_csv(os.path.join(RESULTS_DIR, "predictions_comparison.csv"), index=False)
    
    # 4. Evaluointi
    true_labels = df["true_label"].tolist()
    
    evaluate_and_save(true_labels, finbert_preds, "finbert")
    evaluate_and_save(true_labels, gpt_preds, "gpt-4o-mini")
    
    print(f"\nKaikki valmista! Vertailudata ja kuvat löytyvät kansiosta: {RESULTS_DIR}/")

if __name__ == "__main__":
    main()