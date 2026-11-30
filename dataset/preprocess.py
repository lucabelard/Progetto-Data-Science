"""
Script di preprocessing per BarmanBot.
- Se dataset/all_drinks.csv non è presente, scarica automaticamente i dati
  dalle API pubbliche di TheCocktailDB (stesso schema del dataset Kaggle).
- Pulisce i dati, rimuove duplicati, normalizza gli ingredienti.
- Genera dataset/drinks_clean.csv.
- Esporta le liste univoche di cocktail e ingredienti in dataset/lookup_cocktails.txt
  e dataset/lookup_ingredients.txt per aggiornare le lookup tables di Rasa.
"""

import json
import os
import string
import time
import urllib.request
from pathlib import Path
from typing import List

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_CSV = BASE_DIR / "all_drinks.csv"
CLEAN_CSV = BASE_DIR / "drinks_clean.csv"
LOOKUP_COCKTAILS = BASE_DIR / "lookup_cocktails.txt"
LOOKUP_INGREDIENTS = BASE_DIR / "lookup_ingredients.txt"

INGREDIENT_COLS = [f"strIngredient{i}" for i in range(1, 16)]
MEASURE_COLS = [f"strMeasure{i}" for i in range(1, 16)]

# Traduzioni ENG -> ITA per rendere le ricette leggibili in italiano
ENG_TO_ITA_INGREDIENTS = {
    "tonic water": "Acqua tonica",
    "soda water": "Soda (acqua frizzante)",
    "club soda": "Soda (acqua frizzante)",
    "water": "Acqua",
    "lemon juice": "Succo di limone",
    "lemon": "Limone",
    "lemon peel": "Scorza di limone",
    "lime juice": "Succo di lime",
    "lime": "Lime",
    "orange juice": "Succo d'arancia",
    "orange": "Arancia",
    "orange peel": "Scorza d'arancia",
    "pineapple juice": "Succo d'ananas",
    "cranberry juice": "Succo di mirtillo",
    "grapefruit juice": "Succo di pompelmo",
    "tomato juice": "Succo di pomodoro",
    "apple juice": "Succo di mela",
    "light rum": "Rum bianco",
    "white rum": "Rum bianco",
    "dark rum": "Rum scuro",
    "spiced rum": "Rum speziato",
    "sweet vermouth": "Vermouth rosso",
    "dry vermouth": "Vermouth secco",
    "mint": "Menta",
    "sugar": "Zucchero",
    "powdered sugar": "Zucchero a velo",
    "brown sugar": "Zucchero di canna",
    "sugar syrup": "Sciroppo di zucchero",
    "simple syrup": "Sciroppo di zucchero",
    "grenadine": "Granatina",
    "honey": "Miele",
    "ice": "Ghiaccio",
    "crushed ice": "Ghiaccio tritato",
    "salt": "Sale",
    "pepper": "Pepe",
    "coffee": "Caffè",
    "milk": "Latte",
    "heavy cream": "Panna",
    "light cream": "Panna leggera",
    "cream": "Panna",
    "coconut milk": "Latte di cocco",
    "coconut cream": "Crema di cocco",
    "egg white": "Albume d'uovo",
    "egg": "Uovo",
    "strawberries": "Fragole",
    "strawberry": "Fragola",
    "cucumber": "Cetriolo",
    "ginger": "Zenzero",
    "cinnamon": "Cannella",
    "cherry": "Ciliegia",
    "maraschino cherry": "Ciliegia al maraschino",
    "olive": "Oliva",
    "red wine": "Vino rosso",
    "white wine": "Vino bianco",
    "beer": "Birra",
    "lager": "Birra lager",
    "peach schnapps": "Liquore alla pesca",
    "peach nectar": "Nettare di pesca",
}

MANUAL_IT_INSTRUCTIONS = {
    "boyarsky": "Versa uno strato di vodka sopra la granatina, poi aggiungi qualche goccia di salsa Tabasco.",
}


def download_from_thecocktaildb(output_path: Path) -> None:
    """Scarica i cocktail dall'API pubblica gratuita di TheCocktailDB."""
    print("dataset/all_drinks.csv non trovato. Download da TheCocktailDB API in corso...")
    all_drinks = []
    seen_ids = set()

    chars = list(string.ascii_lowercase) + list(string.digits)
    for ch in chars:
        url = f"https://www.thecocktaildb.com/api/json/v1/1/search.php?f={ch}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "BarmanBot/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                drinks = data.get("drinks") or []
                for d in drinks:
                    drink_id = d.get("idDrink")
                    if drink_id and drink_id not in seen_ids:
                        seen_ids.add(drink_id)
                        all_drinks.append(d)
        except Exception as exc:
            print(f"  [WARN] Errore per lettera '{ch}': {exc}")
        time.sleep(0.05)

    if not all_drinks:
        raise RuntimeError(
            "Impossibile scaricare i dati da TheCocktailDB. "
            "Scarica manualmente all_drinks.csv da Kaggle (ai-first/cocktail-ingredients) "
            "e posizionalo in dataset/all_drinks.csv."
        )

    df = pd.DataFrame(all_drinks)
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Scaricati {len(df)} cocktail in {output_path}")


def clean_str(val) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if s.lower() in {"nan", "none", "null", ""}:
        return ""
    return s


def preprocess() -> pd.DataFrame:
    if not RAW_CSV.exists():
        download_from_thecocktaildb(RAW_CSV)

    df = pd.read_csv(RAW_CSV, encoding="utf-8", low_memory=False)
    print(f"Caricato {RAW_CSV.name}: {len(df)} righe originali.")

    # Assicura la presenza delle colonne attese
    required_base = [
        "strDrink",
        "strCategory",
        "strAlcoholic",
        "strGlass",
        "strInstructions",
        "strDrinkThumb",
    ]
    for col in required_base + INGREDIENT_COLS + MEASURE_COLS:
        if col not in df.columns:
            df[col] = ""

    # Pulizia campi principali
    df["strDrink"] = df["strDrink"].apply(clean_str)
    df = df[df["strDrink"] != ""].copy()

    # Rimozione duplicati su strDrink (case-insensitive)
    df["_drink_lower"] = df["strDrink"].str.lower()
    df = df.drop_duplicates(subset=["_drink_lower"], keep="first").drop(
        columns=["_drink_lower"]
    )

    df["strCategory"] = df["strCategory"].apply(lambda x: clean_str(x) or "Cocktail")
    df["strAlcoholic"] = df["strAlcoholic"].apply(lambda x: clean_str(x) or "Alcoholic")
    df["strGlass"] = df["strGlass"].apply(lambda x: clean_str(x) or "Cocktail glass")
    if "strInstructionsIT" not in df.columns:
        df["strInstructionsIT"] = ""

    # Preferisce le istruzioni in italiano (strInstructionsIT), con fallback manuale o inglese
    def pick_italian_instructions(row) -> str:
        it_text = clean_str(row.get("strInstructionsIT", ""))
        if it_text:
            return it_text
        manual = MANUAL_IT_INSTRUCTIONS.get(row["strDrink"].lower(), "")
        if manual:
            return manual
        return clean_str(row.get("strInstructions", ""))

    df["strInstructions"] = df.apply(pick_italian_instructions, axis=1)
    df["strDrinkThumb"] = df["strDrinkThumb"].apply(clean_str)

    # Normalizza valori strAlcoholic per coerenza
    def normalize_alcoholic(val: str) -> str:
        low = val.lower()
        if "non" in low:
            return "Non alcoholic"
        if "optional" in low:
            return "Optional alcohol"
        return "Alcoholic"

    df["strAlcoholic"] = df["strAlcoholic"].apply(normalize_alcoholic)

    ingredients_list_col: List[str] = []
    ingredients_count_col: List[int] = []
    recipe_formatted_col: List[str] = []
    unique_ingredients = set()

    for _, row in df.iterrows():
        ings = []
        recipe_lines = []
        for i in range(1, 16):
            ing = clean_str(row.get(f"strIngredient{i}", ""))
            meas = clean_str(row.get(f"strMeasure{i}", ""))
            if ing:
                ing_norm = " ".join(ing.lower().split())
                if ing_norm not in ings:
                    ings.append(ing_norm)
                unique_ingredients.add(ing_norm)
                ing_display = ENG_TO_ITA_INGREDIENTS.get(ing_norm, ing)
                if meas:
                    recipe_lines.append(f"- {meas} {ing_display}")
                else:
                    recipe_lines.append(f"- {ing_display}")

        ingredients_list_col.append("|".join(ings))
        ingredients_count_col.append(len(ings))
        recipe_formatted_col.append("\n".join(recipe_lines))

    df["ingredients_list"] = ingredients_list_col
    df["ingredients_count"] = ingredients_count_col
    df["recipe_formatted"] = recipe_formatted_col

    # Scarta eventuali ricette senza ingredienti
    df = df[df["ingredients_count"] > 0].copy()

    # Seleziona le colonne utili per il dataset pulito
    keep_cols = [
        "strDrink",
        "strCategory",
        "strAlcoholic",
        "strGlass",
        "strInstructions",
        "strDrinkThumb",
        "ingredients_list",
        "ingredients_count",
        "recipe_formatted",
    ]
    clean_df = df[keep_cols].reset_index(drop=True)
    clean_df.to_csv(CLEAN_CSV, index=False, encoding="utf-8")
    print(f"Salvato {CLEAN_CSV.name}: {len(clean_df)} cocktail puliti.")

    # Esporta lookup tables
    cocktails_sorted = sorted(clean_df["strDrink"].unique())
    ingredients_sorted = sorted(unique_ingredients)

    LOOKUP_COCKTAILS.write_text("\n".join(cocktails_sorted), encoding="utf-8")
    LOOKUP_INGREDIENTS.write_text("\n".join(ingredients_sorted), encoding="utf-8")
    print(
        f"Esportate lookup tables: {len(cocktails_sorted)} cocktail, "
        f"{len(ingredients_sorted)} ingredienti unici."
    )
    return clean_df


if __name__ == "__main__":
    preprocess()
