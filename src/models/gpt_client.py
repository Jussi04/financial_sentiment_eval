# AI-generated
import os
import time
from openai import OpenAI
from src.config import OPENAI_API_KEY, FEW_SHOT_EXAMPLES

client = OpenAI(api_key=OPENAI_API_KEY)

def predict_sentiment_gpt(text: str, use_few_shot: bool = False, seed: int = 42, max_retries=3, base_wait_time=3) -> tuple[str, int]:
    """
    Palauttaa: (luokiteltu_label, käytetyt_tokenit)
    Kutsuu OpenAI API:a turvallisesti eksponentiaalisella viiveellä.
    Tukee Few-Shot -promptausta ja dynaamista siemenlukua.
    """
    wait_time = base_wait_time
    
    for attempt in range(1, max_retries + 1):
        try:
            messages = [
                {"role": "system", "content": "You are a financial sentiment analysis assistant. Respond with ONLY ONE of the following words: positive, negative, or neutral."}
            ]
            
            # Lisätään Few-Shot -esimerkit, jos asetus on päällä
            if use_few_shot:
                for example in FEW_SHOT_EXAMPLES:
                    messages.append({"role": "user", "content": f"Classify the sentiment of this text:\n\n{example['text']}"})
                    messages.append({"role": "assistant", "content": example['label']})
                    
            # Varsinainen luokiteltava teksti
            messages.append({"role": "user", "content": f"Classify the sentiment of this text:\n\n{text}"})

            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0.0,
                seed=seed
            )
            
            # Siivotaan vastauksesta välilyönnit, pisteet ja lainausmerkit
            label = response.choices[0].message.content.strip(" .'\"").lower()
            tokens = response.usage.total_tokens
            
            # Hallusinaatioiden tunnistus
            if label not in ["positive", "negative", "neutral"]:
                print(f"\nVaroitus: GPT palautti odottamattoman vastauksen: '{label}'")
                return "error", tokens
                
            return label, tokens
            
        except Exception as e:
            print(f"\n[-] GPT API VIRHE (Yritys {attempt}/{max_retries}): {e}")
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