# Talousuutisten sentimenttianalyysi: FinBERT vs. GPT-4o-mini

Tämä repositorio sisältää kandidaatintutkielmaa varten rakennetun, toistettavan testausputken, joka vertailee erikoistuneen kielimallin (**FinBERT**) ja yleiskäyttöisen suuren kielimallin (**GPT-4o-mini**) luokittelutarkkuutta talousuutisten sentimenttianalyysissa.

> **Huomio tekoälyn käytöstä (AI-generated):** Tämän ohjelmiston lähdekoodi ja dokumentaatio on tuotettu tekoälyavusteisesti (AI-generated). Tekijä on määritellyt tutkimusasetelman, arkkitehtuuriset vaatimukset sekä tarkistanut ja validoinut koodin toiminnan ja tulokset.

---

## Tutkimusasetelma ja menetelmät

* **Aineisto:** [Financial PhraseBank](https://huggingface.co/datasets/financial_phrasebank) (ladattu Hugging Face `datasets` -kirjaston kautta).
* **Otoskoko ja validointi:** Aineistosta poimitaan 1000 rivin satunnaisotos kolmella eri kiinteällä siemenluvulla (`42`, `123`, `999`) tulosten vakauden ja tilastollisen luotettavuuden varmistamiseksi.
* **Vertailtavat mallit:**
  1. **FinBERT (`ProsusAI/finbert`):** Talousdataan hienosäädetty BERT-malli, jota ajetaan paikallisesti CPU:lla `transformers`-kirjaston kautta.
  2. **GPT-4o-mini (Zero-Shot):** OpenAI API:n kautta ajettava malli ilman esimerkkejä (`temperature=0.0`).
  3. **GPT-4o-mini (Few-Shot):** OpenAI API:n kautta ajettava malli, jolle annetaan kolme esimerkkilausetta (positiivinen, negatiivinen, neutraali) kontekstiksi (`temperature=0.0`).
* **Evaluaatiometriikat:** Accuracy, Precision, Recall, F1-score sekä sekaannusmatriisit (Confusion Matrix). Lisäksi mitataan mallien suoritusaika sekä GPT-mallin token-kulutus ja arvioitu API-kustannus.

---

## Projektin rakenne

```text
financial_sentiment_eval/
├── data/
│   └── processed/              # Esikäsitelty datasetti (luodaan automaattisesti)
├── results/
│   ├── seed_42/                # Siemenlukukohtaiset tulokset ja välitallennukset
│   ├── seed_123/
│   └── seed_999/
├── src/
│   ├── models/
│   │   ├── finbert.py          # Paikallinen FinBERT-luokittelija
│   │   └── gpt_client.py       # OpenAI API -asiakas (Zero/Few-Shot + retry-logiikka)
│   ├── config.py               # Asetukset, polut, siemenluvut ja Few-Shot -esimerkit
│   ├── data_loader.py          # Aineiston lataus ja esikäsittely
│   └── evaluation.py           # Metriikoiden laskenta ja sekaannusmatriisien tallennus
├── .env                        # API-avaimet (ei versionhallinnassa)
├── main.py                     # Pääohjelma (monisiemeninen ajo ja välitallennus)
├── requirements.txt            # Python-riippuvuudet
└── README.md
```

---

## Asennus ja käyttöönotto

### 1. Riippuvuuksien asennus

Asenna projektin vaatimat kirjastot:

```bash
pip install -r requirements.txt
pip install torch transformers
```

**Huomio toistettavuudesta (Hugging Face -riippuvuudet):**  
`financial_phrasebank` käyttää vanhemman mallista latausskriptiä, jota `datasets >= 3.0.0` ei enää tue. Varmista yhteensopivuus lukitsemalla seuraavat versiot:

```bash
pip install "datasets<3.0.0" "huggingface_hub==0.22.2"
```

### 2. Ympäristömuuttujat

Luo projektin juureen `.env`-tiedosto ja lisää OpenAI:n API-avain:

```env
OPENAI_API_KEY=sk-oma_openai_avaimesi
```

*(FinBERT ajetaan paikallisesti, joten Hugging Face -avainta ei tarvita.)*

---

## Käyttö

Ohjelma käynnistetään projektin juuresta:

```bash
python main.py
```

Ensimmäisellä ajokerralla ohjelma lataa Financial PhraseBank -aineiston ja FinBERT-mallin painot (~440 MB) paikalliseen välimuistiin.

### Testiajo vs. varsinainen tutkimusajo

`main.py`-tiedostossa on asetus `IS_TEST_RUN`:
* `IS_TEST_RUN = True`: Ajaa nopean 20 rivin testiotoksen jokaisella siemenluvulla putken ja promptien toimivuuden varmistamiseksi.
* `IS_TEST_RUN = False`: Ajaa varsinaisen 1000 rivin tutkimusotoksen kaikilla kolmella siemenluvulla (3 × 1000 riviä).

*Muista poistaa vanha `results/`-kansio vaihtaessasi testiajosta varsinaiseen ajoon.*

### Vikasietoisuus (Checkpointing)

Ohjelma tallentaa edistymisen levylle 50 rivin välein tiedostoon `results/seed_<siemen>/checkpoint.csv`. Jos ajo keskeytyy (esim. verkkokatkos tai `Ctrl + C`), ohjelma jatkaa seuraavalla käynnistyskerralla suoraan siitä kohdasta, mihin se jäi. GPT-kutsuissa on lisäksi eksponentiaalinen uudelleenyritys (exponential backoff) ohimenevien API-häiriöiden varalta.

---

## Tulostiedostot

Jokaiselle siemenluvulle (`seed_42`, `seed_123`, `seed_999`) tallentuu:
* `checkpoint.csv`: Kaikki otoksen tekstit, todelliset luokat (`true_label`) sekä mallien ennusteet (`finbert_pred`, `gpt_zero_pred`, `gpt_few_pred`).
* `finbert_stats.txt`, `gpt_zero_stats.txt`, `gpt_few_stats.txt`: Suoritusajat, käytetyt tokenit ja arvioidut kustannukset.
* Evaluaatiotulokset (`.json`-metriikat ja `.png`-sekaannusmatriisit) jokaiselle mallille ja siemenluvulle.
