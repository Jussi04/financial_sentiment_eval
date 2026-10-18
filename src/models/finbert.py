# AI-generated
from transformers import pipeline
import torch

# Ladataan malli paikallisesti muistiin (tapahtuu vain kerran, kun ohjelma käynnistyy)
print("Ladataan FinBERT-mallia paikallisesti (tämä kestää hetken ensimmäisellä kerralla)...")

# Pakotetaan CPU-ajo varmuuden vuoksi, jotta se toimii läppärillä suoraan
device = -1 

# Ladataan nimenomaan ProsusAI:n talousdataan koulutettu FinBERT
finbert_pipeline = pipeline("text-classification", model="ProsusAI/finbert", device=device)

def predict_sentiment_finbert(text: str) -> str:
    """
    Pyytää FinBERT-mallilta luokittelun lokaalisti asennetun Transformers-kirjaston kautta.
    """
    try:
        # Pipeline palauttaa listan dict-objekteja, esim. [{'label': 'positive', 'score': 0.85}]
        result = finbert_pipeline(text)
        best_label = result[0]['label'].lower()
        return best_label
    except Exception as e:
        print(f"\nFinBERT lokaali virhe: {e}")
        return "error"