# AI-generated
import os
import random
import numpy as np
from dotenv import load_dotenv

# Lataa ympäristömuuttujat .env-tiedostosta
load_dotenv()

# Tietoturva
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY puuttuu .env-tiedostosta. Lisää se ennen ajoa.")

# Toistettavuus: Kiinteä siemenluku
RANDOM_SEED = 42

def set_seeds(seed: int = RANDOM_SEED):
    """Asettaa kiinteät siemenluvut kaikille kirjastoille toistettavuuden takaamiseksi."""
    random.seed(seed)
    np.random.seed(seed)

# Tiedostopolut
DATA_DIR = "data"
RESULTS_DIR = "results"
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "processed", "financial_phrasebank.csv")

# Data-asetukset
HF_DATASET_NAME = "financial_phrasebank"
# Valitaan "sentences_allagree" (kaikki annotoijat samaa mieltä) korkealaatuisimman datan saamiseksi. 
# Vaihtoehto: "sentences_75agree" jos halutaan isompi datasetti.
HF_DATASET_CONFIG = "sentences_allagree" 

# Financial Phrasebank alkuperäiset labelit: 0=negative, 1=neutral, 2=positive
LABEL_MAPPING = {0: "negative", 1: "neutral", 2: "positive"}