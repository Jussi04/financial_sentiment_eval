# AI-generated
import os
from openai import OpenAI
from src.config import OPENAI_API_KEY, RANDOM_SEED

# Alustetaan OpenAI-asiakasohjelma
client = OpenAI(api_key=OPENAI_API_KEY)

def predict_sentiment_gpt(text: str) -> str:
    """
    Pyytää GPT-4o-mini -mallilta luokittelun tekstiin.
    Palauttaa: 'positive', 'negative' tai 'neutral'.
    """
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a financial sentiment analysis assistant. Respond with ONLY ONE of the following words: positive, negative, or neutral."},
                {"role": "user", "content": f"Classify the sentiment of this text:\n\n{text}"}
            ],
            temperature=0.0, # Sääntö 1: Toistettavuus
            seed=RANDOM_SEED # Sääntö 1: Toistettavuus
        )
        
        # Puhdistetaan vastaus
        label = response.choices[0].message.content.strip().lower()
        
        # Varmistetaan, että vastaus on sallitussa muodossa
        if label not in ["positive", "negative", "neutral"]:
            return "neutral" # Fallback, jos malli hallusinoi (epätodennäköistä tällä promptilla)
            
        return label
        
    except Exception as e:
        print(f"GPT API Virhe: {e}")
        return "error"