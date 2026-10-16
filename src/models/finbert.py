# AI-generated
import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()
HF_API_KEY = os.getenv("HUGGINGFACE_API_KEY")

if not HF_API_KEY:
    raise ValueError("HUGGINGFACE_API_KEY puuttuu .env-tiedostosta. Lisää se ennen ajoa.")

# ProsusAI:n FinBERT on alan standardi talousdatan luokitteluun
API_URL = "https://api-inference.huggingface.co/models/ProsusAI/finbert"
HEADERS = {"Authorization": f"Bearer {HF_API_KEY}"}

def predict_sentiment_finbert(text: str) -> str:
    """
    Pyytää FinBERT-mallilta luokittelun Hugging Face API:n kautta.
    """
    payload = {"inputs": text}
    max_retries = 5  # Nostettu hieman kylmäkäynnistystä varten
    wait_time = 5
    
    for attempt in range(max_retries):
        try:
            response = requests.post(API_URL, headers=HEADERS, json=payload, timeout=20)
            
            # API palauttaa 200 OK kun malli vastaa normaalisti
            if response.status_code == 200:
                result = response.json()
                # Vastaus on muotoa [[{'label': 'positive', 'score': 0.8}, ...]]
                best_label = result[0][0]['label'].lower()
                return best_label
                
            # 503 tarkoittaa yleensä, että mallia ladataan palvelimen muistiin
            elif response.status_code == 503:
                print(f"FinBERT heräilee (503). Odotetaan {wait_time} s...")
                time.sleep(wait_time)
                wait_time += 5  # Kasvatetaan odotusta (5s, 10s, 15s...)
                continue
            else:
                print(f"FinBERT API odottamaton koodi {response.status_code}: {response.text}")
                time.sleep(5)
                
        except requests.exceptions.RequestException as e:
            print(f"FinBERT yhteysvirhe: {e}")
            time.sleep(5)
            
    return "error"