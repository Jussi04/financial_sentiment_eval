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

# Tutkimuksen siemenluvut (3 kpl) ristiinvaliointia varten
SEEDS = [42, 123, 999]

# Few-Shot -esimerkit GPT:lle (opettaa mallille halutun tyylin ja nyanssit)
FEW_SHOT_EXAMPLES = [
    {"text": "Operating profit rose to EUR 12.5 mn from EUR 8.2 mn in the corresponding period in 2007.", "label": "positive"},
    {"text": "The company expects its net sales to fall in the second quarter.", "label": "negative"},
    {"text": "The contract is valid until the end of 2024.", "label": "neutral"}
]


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