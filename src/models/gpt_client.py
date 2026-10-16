# AI-generated
import os
import time
from openai import OpenAI
from src.config import OPENAI_API_KEY, RANDOM_SEED

client = OpenAI(api_key=OPENAI_API_KEY)

def predict_sentiment_gpt(text: str, max_retries=3, base_wait_time=3) -> tuple[str, int]:
    """
    Palauttaa: (luokiteltu_label, käytetyt_tokenit)
    Kutsuu OpenAI API:a turvallisesti eksponentiaalisella viiveellä.
    """
    wait_time = base_wait_time
    
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a financial sentiment analysis assistant. Respond with ONLY ONE of the following words: positive, negative, or neutral."},
                    {"role": "user", "content": f"Classify the sentiment of this text:\n\n{text}"}
                ],
                temperature=0.0,
                seed=RANDOM_SEED
            )
            
            # Siivotaan vastauksesta välilyönnit, pisteet ja lainausmerkit
            label = response.choices[0].message.content.strip(" .'\"").lower()
            tokens = response.usage.total_tokens
            
            # Hallusinaatioiden tunnistus
            if label not in ["positive", "negative", "neutral"]:
                print(f"Varoitus: GPT palautti odottamattoman vastauksen: '{label}'")
                return "error", tokens
                
            return label, tokens
            
        except Exception as e:
            print(f"[-] GPT API VIRHE (Yritys {attempt}/{max_retries}): {e}")
            if attempt < max_retries:
                print(f"[*] Palvelin ruuhkainen tai yhteys katkesi. Odotetaan {wait_time} sekuntia...")
                time.sleep(wait_time)
                wait_time *= 2  # Eksponentiaalinen viive (3s, 6s, 12s...)
            else:
                print("\n" + "!"*70)
                print("[!] CRITICAL HALT: API LOPULLISESTI SAAVUTTAMATTOMISSA TÄLLÄ KIERROKSELLA.")
                print("!"*70)
                return "error", 0

    return "error", 0