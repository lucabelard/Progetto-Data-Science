"""
Custom Actions e FormValidationActions per BarmanBot (Rasa 3.6 + Telegram).
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Text

import pandas as pd
from rapidfuzz import fuzz, process
from rasa_sdk import Action, FormValidationAction, Tracker
from rasa_sdk.events import AllSlotsReset, SlotSet, UserUtteranceReverted
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.types import DomainDict

# Percorso del dataset pulito
BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV_PATH = BASE_DIR / "dataset" / "drinks_clean.csv"

# Comandi per tornare allo step precedente dentro i form
BACK_TOKENS: Set[str] = {
    "__back__",
    "indietro",
    "torna indietro",
    "precedente",
    "cambia ingredienti",
    "⬅️ torna indietro",
    "⬅️ cambia ingredienti",
}

# Bottoni del menu principale
MAIN_MENU_BUTTONS: List[Dict[str, str]] = [
    {"title": "🏠 Cosa ho in casa", "payload": "/start_pantry_match"},
    {"title": "🎲 Consigliami un cocktail", "payload": "/start_recommendation"},
    {"title": "🍹 Cocktail analcolici", "payload": "/ask_mocktails"},
    {"title": "🥃 Cerca per distillato", "payload": "/ask_by_spirit"},
    {"title": "📖 Cerca una ricetta", "payload": "/ask_cocktail_recipe"},
    {"title": "🎰 Sorprendimi (casuale)", "payload": "/ask_random_cocktail"},
]

# Bottoni rapidi per distillati popolari
POPULAR_SPIRITS_BUTTONS: List[Dict[str, str]] = [
    {"title": "🍸 Gin", "payload": '/ask_by_spirit{"ingredient":"gin"}'},
    {"title": "🍸 Vodka", "payload": '/ask_by_spirit{"ingredient":"vodka"}'},
    {"title": "🥃 Rum", "payload": '/ask_by_spirit{"ingredient":"rum"}'},
    {"title": "🥃 Whiskey", "payload": '/ask_by_spirit{"ingredient":"whiskey"}'},
    {"title": "🌵 Tequila", "payload": '/ask_by_spirit{"ingredient":"tequila"}'},
    {"title": "🥂 Prosecco", "payload": '/ask_by_spirit{"ingredient":"prosecco"}'},
    {"title": "🏠 Torna al menu", "payload": "/greet"},
]

# Bottoni rapidi per ricette classiche
CLASSIC_RECIPES_BUTTONS: List[Dict[str, str]] = [
    {"title": "🍸 Mojito", "payload": '/ask_cocktail_recipe{"cocktail_name":"Mojito"}'},
    {"title": "🍊 Negroni", "payload": '/ask_cocktail_recipe{"cocktail_name":"Negroni"}'},
    {"title": "🍹 Margarita", "payload": '/ask_cocktail_recipe{"cocktail_name":"Margarita"}'},
    {"title": "🥂 Spritz", "payload": '/ask_cocktail_recipe{"cocktail_name":"Spritz"}'},
    {"title": "🥃 Moscow Mule", "payload": '/ask_cocktail_recipe{"cocktail_name":"Moscow Mule"}'},
    {"title": "🏠 Torna al menu", "payload": "/greet"},
]

# Dizionario di traduzione/normalizzazione ITA -> ENG per ingredienti
ITA_TO_ENG_INGREDIENTS: Dict[str, str] = {
    # Toniche, soda e bibite
    "tonica": "tonic water",
    "acqua tonica": "tonic water",
    "schweppes": "tonic water",
    "tonic": "tonic water",
    "soda": "soda water",
    "acqua frizzante": "soda water",
    "acqua gassata": "soda water",
    "seltz": "soda water",
    "acqua": "water",
    "cola": "coca-cola",
    "coca cola": "coca-cola",
    "coca": "coca-cola",
    "ginger beer": "ginger beer",
    "ginger ale": "ginger ale",
    "sprite": "sprite",
    "7-up": "7-up",
    "lemon soda": "lemonade",
    "lemonsoda": "lemonade",
    "limonata": "lemonade",
    # Agrumi e succhi
    "limone": "lemon juice",
    "succo di limone": "lemon juice",
    "succo di limoni": "lemon juice",
    "scorza di limone": "lemon peel",
    "lime": "lime juice",
    "succo di lime": "lime juice",
    "arancia": "orange juice",
    "succo d'arancia": "orange juice",
    "succo di arancia": "orange juice",
    "spremuta d'arancia": "orange juice",
    "spremuta": "orange juice",
    "ananas": "pineapple juice",
    "succo d'ananas": "pineapple juice",
    "succo di ananas": "pineapple juice",
    "mirtillo": "cranberry juice",
    "succo di mirtillo": "cranberry juice",
    "succo di mirtilli": "cranberry juice",
    "pompelmo": "grapefruit juice",
    "succo di pompelmo": "grapefruit juice",
    "pomodoro": "tomato juice",
    "succo di pomodoro": "tomato juice",
    "mela": "apple juice",
    "succo di mela": "apple juice",
    # Distillati e liquori
    "rum bianco": "light rum",
    "rum chiaro": "light rum",
    "white rum": "light rum",
    "rum scuro": "dark rum",
    "rum nero": "dark rum",
    "rum speziato": "spiced rum",
    "vermouth rosso": "sweet vermouth",
    "vermouth dolce": "sweet vermouth",
    "vermouth bianco": "dry vermouth",
    "vermouth secco": "dry vermouth",
    "whisky": "whiskey",
    "prosecco": "prosecco",
    "champagne": "champagne",
    "vino rosso": "red wine",
    "vino bianco": "white wine",
    "birra": "beer",
    # Erbe, dolcificanti e altri
    "menta": "mint",
    "foglie di menta": "mint",
    "menta fresca": "mint",
    "zucchero": "sugar",
    "zucchero bianco": "sugar",
    "zucchero di canna": "sugar",
    "sciroppo di zucchero": "sugar syrup",
    "sciroppo semplice": "sugar syrup",
    "granatina": "grenadine",
    "miele": "honey",
    "ghiaccio": "ice",
    "cubetti di ghiaccio": "ice",
    "sale": "salt",
    "pepe": "pepper",
    "caffè": "coffee",
    "caffe": "coffee",
    "espresso": "espresso",
    "latte": "milk",
    "panna": "heavy cream",
    "crema di cocco": "coconut cream",
    "latte di cocco": "coconut milk",
    "uovo": "egg white",
    "albume": "egg white",
    "fragole": "strawberries",
    "fragola": "strawberries",
    "cetriolo": "cucumber",
    "zenzero": "ginger",
    "cannella": "cinnamon",
    "angostura": "angostura bitters",
    "tabasco": "tabasco sauce",
    "worcestershire": "worcestershire sauce",
}

# Traduzione ENG -> ITA per mostrare ingredienti leggibili nei messaggi
ENG_TO_ITA_INGREDIENTS: Dict[str, str] = {
    "tonic water": "acqua tonica",
    "soda water": "soda",
    "water": "acqua",
    "coca-cola": "Coca-Cola",
    "lemon juice": "succo di limone",
    "lemon peel": "scorza di limone",
    "lemon": "limone",
    "lime juice": "succo di lime",
    "lime": "lime",
    "orange juice": "succo d'arancia",
    "orange": "arancia",
    "orange peel": "scorza d'arancia",
    "pineapple juice": "succo d'ananas",
    "cranberry juice": "succo di mirtillo",
    "grapefruit juice": "succo di pompelmo",
    "tomato juice": "succo di pomodoro",
    "apple juice": "succo di mela",
    "light rum": "rum bianco",
    "dark rum": "rum scuro",
    "spiced rum": "rum speziato",
    "sweet vermouth": "vermouth rosso",
    "dry vermouth": "vermouth secco",
    "red wine": "vino rosso",
    "white wine": "vino bianco",
    "beer": "birra",
    "mint": "menta",
    "sugar": "zucchero",
    "powdered sugar": "zucchero a velo",
    "brown sugar": "zucchero di canna",
    "sugar syrup": "sciroppo di zucchero",
    "simple syrup": "sciroppo di zucchero",
    "grenadine": "granatina",
    "honey": "miele",
    "ice": "ghiaccio",
    "crushed ice": "ghiaccio tritato",
    "salt": "sale",
    "pepper": "pepe",
    "coffee": "caffè",
    "milk": "latte",
    "heavy cream": "panna",
    "light cream": "panna leggera",
    "cream": "panna",
    "coconut cream": "crema di cocco",
    "coconut milk": "latte di cocco",
    "egg white": "albume d'uovo",
    "egg": "uovo",
    "strawberries": "fragole",
    "cucumber": "cetriolo",
    "ginger": "zenzero",
    "cinnamon": "cannella",
    "nutmeg": "noce moscata",
    "cherry": "ciliegia",
    "maraschino cherry": "ciliegia al maraschino",
    "olive": "oliva",
    "angostura bitters": "Angostura",
    "bitters": "bitter",
    "tabasco sauce": "Tabasco",
    "worcestershire sauce": "salsa Worcestershire",
    "carbonated water": "acqua frizzante",
    "club soda": "soda",
    "lemonade": "limonata / lemon soda",
    "ginger beer": "ginger beer",
    "ginger ale": "ginger ale",
}

# Traduzioni ENG -> ITA per etichette alcolico, categoria e bicchieri
ALCOHOLIC_IT_LABELS: Dict[str, str] = {
    "alcoholic": "Alcolico",
    "non alcoholic": "Analcolico",
    "optional alcohol": "Alcol opzionale",
}

ALCOHOLIC_PLURAL_IT: Dict[str, str] = {
    "alcoholic": "alcolici",
    "non alcoholic": "analcolici",
    "optional alcohol": "con alcol opzionale",
}

CATEGORY_IT_LABELS: Dict[str, str] = {
    "cocktail": "Cocktail classico",
    "ordinary drink": "Drink tradizionale",
    "shot": "Shot",
    "punch / party drink": "Punch / Drink da festa",
    "coffee / tea": "Caffè e tè",
    "soft drink": "Analcolico / Bibita",
    "shake": "Frappè / Shake",
    "homemade liqueur": "Liquore fatto in casa",
    "cocoa": "Cioccolata",
    "beer": "Birra",
    "other / unknown": "Altro",
    "other/unknown": "Altro",
    "any": "qualsiasi",
}

GLASS_IT_LABELS: Dict[str, str] = {
    "highball glass": "Bicchiere Highball",
    "cocktail glass": "Coppa da cocktail",
    "old-fashioned glass": "Bicchiere Old-Fashioned",
    "collins glass": "Bicchiere Collins",
    "shot glass": "Bicchierino da shot",
    "hurricane glass": "Bicchiere Hurricane",
    "margarita glass": "Coppa Margarita",
    "champagne flute": "Flûte da champagne",
    "wine glass": "Calice da vino",
    "whiskey sour glass": "Bicchiere Whiskey Sour",
    "coffee mug": "Tazza da caffè",
    "copper mug": "Tazza di rame",
    "pitcher": "Caraffa",
    "punch bowl": "Ciotola da punch",
    "beer mug": "Boccale da birra",
    "pint glass": "Pinta",
    "irish coffee cup": "Bicchiere da Irish Coffee",
    "martini glass": "Coppa Martini",
    "coupe glass": "Coppa Champagne",
}

# Cache globale del DataFrame per evitare riletture continue da disco
_DRINKS_DF: Optional[pd.DataFrame] = None


def load_drinks_df() -> pd.DataFrame:
    """Carica e memorizza in cache dataset/drinks_clean.csv."""
    global _DRINKS_DF
    if _DRINKS_DF is None:
        if not CLEAN_CSV_PATH.exists():
            raise FileNotFoundError(
                f"Dataset non trovato in {CLEAN_CSV_PATH}. "
                "Esegui prima: python dataset/preprocess.py"
            )
        df = pd.read_csv(CLEAN_CSV_PATH, encoding="utf-8")
        df["strDrink"] = df["strDrink"].fillna("").astype(str)
        df["strCategory"] = df["strCategory"].fillna("Cocktail").astype(str)
        df["strAlcoholic"] = df["strAlcoholic"].fillna("Alcoholic").astype(str)
        df["strGlass"] = df["strGlass"].fillna("Cocktail glass").astype(str)
        df["strInstructions"] = df["strInstructions"].fillna("").astype(str)
        df["strDrinkThumb"] = df["strDrinkThumb"].fillna("").astype(str)
        df["ingredients_list"] = df["ingredients_list"].fillna("").astype(str)
        df["recipe_formatted"] = df["recipe_formatted"].fillna("").astype(str)
        df["ingredients_count"] = pd.to_numeric(
            df["ingredients_count"], errors="coerce"
        ).fillna(0).astype(int)
        _DRINKS_DF = df
    return _DRINKS_DF


def display_ingredient_it(ing: str) -> str:
    """Restituisce il nome dell'ingrediente in italiano leggibile."""
    low = ing.strip().lower()
    return ENG_TO_ITA_INGREDIENTS.get(low, ing.strip())


def display_category_it(category: str) -> str:
    """Restituisce la categoria del drink in italiano."""
    low = category.strip().lower()
    return CATEGORY_IT_LABELS.get(low, category.strip())


def format_ingredients_count(count: int) -> str:
    """Restituisce '1 ingrediente' oppure 'N ingredienti' con grammatica corretta."""
    return "1 ingrediente" if count == 1 else f"{count} ingredienti"


def _truncate_utf8(text: str, max_bytes: int = 64) -> str:
    """Tronca una stringa in modo che non superi max_bytes in UTF-8."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def make_recipe_payload(drink_name: str) -> str:
    """Costruisce un payload sicuro (<= 64 byte per Telegram) per chiedere una ricetta."""
    intent_payload = (
        f'/ask_cocktail_recipe{{"cocktail_name":{json.dumps(drink_name, ensure_ascii=False)}}}'
    )
    if len(intent_payload.encode("utf-8")) <= 64:
        return intent_payload
    fallback = f"Ricetta {drink_name}"
    if len(fallback.encode("utf-8")) <= 64:
        return fallback
    return _truncate_utf8(drink_name, 64)


def make_spirit_payload(spirit: str) -> str:
    """Costruisce un payload sicuro (<= 64 byte per Telegram) per cercare per distillato."""
    intent_payload = (
        f'/ask_by_spirit{{"ingredient":{json.dumps(spirit, ensure_ascii=False)}}}'
    )
    if len(intent_payload.encode("utf-8")) <= 64:
        return intent_payload
    return _truncate_utf8(f"Cocktail con {spirit}", 64)


# Equivalenze tra ingrediente generico dell'utente e varianti nel dataset
INGREDIENT_EQUIVALENTS: Dict[str, Set[str]] = {
    "rum": {"rum", "light rum", "dark rum", "white rum", "spiced rum", "gold rum", "añejo rum"},
    "whiskey": {"whiskey", "bourbon", "scotch", "rye whiskey", "irish whiskey", "tennessee whiskey", "blended whiskey"},
    "vermouth": {"vermouth", "sweet vermouth", "dry vermouth"},
    "lemon": {"lemon", "lemon juice", "lemon peel"},
    "lemon juice": {"lemon juice", "lemon", "lemon peel"},
    "lime": {"lime", "lime juice", "lime peel"},
    "lime juice": {"lime juice", "lime", "lime peel"},
    "orange": {"orange", "orange juice", "orange peel"},
    "orange juice": {"orange juice", "orange", "orange peel"},
    "lemonade": {"lemonade", "lemon-lime soda", "bitter lemon", "lemon juice", "lemon", "lemon peel", "sprite", "7-up"},
    "soda water": {"soda water", "club soda", "carbonated water"},
}

# Ingredienti base sempre disponibili in casa (non penalizzano la % di copertura)
PANTRY_STAPLES: Set[str] = {"ice", "crushed ice", "water"}


def user_has_recipe_ingredient(user_set: Set[str], recipe_ing: str) -> bool:
    """Verifica se un ingrediente della ricetta è coperto da quelli dell'utente (incluse varianti)."""
    if recipe_ing in user_set:
        return True
    for user_ing in user_set:
        if recipe_ing in INGREDIENT_EQUIVALENTS.get(user_ing, set()):
            return True
    return False


def is_back_command(value: Any) -> bool:
    """Verifica se l'utente ha chiesto di tornare allo step precedente."""
    if not value:
        return False
    return str(value).strip().lower() in BACK_TOKENS


def normalize_ingredient(raw: str) -> str:
    """Normalizza un singolo ingrediente traducendolo ITA -> ENG se presente."""
    cleaned = raw.strip().lower()
    cleaned = re.sub(
        r"^(ho\s+|abbiamo\s+|in casa ho\s+|un po' di\s+|del\s+|della\s+|dello\s+|dei\s+|degli\s+|delle\s+|il\s+|lo\s+|la\s+|i\s+|gli\s+|le\s+|un\s+|una\s+|l')",
        "",
        cleaned,
    ).strip()
    cleaned = re.sub(r"[.!?]+$", "", cleaned).strip()
    cleaned = " ".join(cleaned.split())
    return ITA_TO_ENG_INGREDIENTS.get(cleaned, cleaned)


def parse_user_ingredients(text: str) -> List[str]:
    """Estrae e normalizza una lista di ingredienti da testo libero."""
    if not text:
        return []
    s = re.sub(
        r"^(ciao\s*,?\s*)?(in casa\s+)?(ho|abbiamo|dispongo di|posseggo)\s+",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    parts = re.split(r"[,;\n]+|\s+ed?\s+", s, flags=re.IGNORECASE)
    normalized: List[str] = []
    for part in parts:
        ing = normalize_ingredient(part)
        if ing and not ing.isdigit() and ing not in normalized:
            normalized.append(ing)
    return normalized


def normalize_alcoholic_choice(value: Any, allow_any: bool = True) -> Optional[str]:
    """Normalizza la scelta alcolico/analcolico/indifferente."""
    if not value:
        return None
    low = str(value).strip().lower()
    if low in {"alcoholic", "alcolico", "alcol", "con alcol", "🍸 alcolico"}:
        return "Alcoholic"
    if low in {
        "non alcoholic",
        "non-alcoholic",
        "analcolico",
        "senza alcol",
        "mocktail",
        "zero alcol",
        "🍹 analcolico",
    }:
        return "Non alcoholic"
    if allow_any and low in {
        "any",
        "indifferente",
        "qualsiasi",
        "entrambi",
        "tutti",
        "fa lo stesso",
        "è uguale",
        "e uguale",
        "uguale",
        "🤷 indifferente",
        "🤷 è uguale",
    }:
        return "Any"
    return None


def normalize_category_choice(value: Any) -> Optional[str]:
    """Normalizza la scelta della categoria del drink."""
    if not value:
        return None
    low = str(value).strip().lower()
    if low in {
        "cocktail",
        "classico",
        "classico/cocktail",
        "cocktail classico",
        "🍸 classico/cocktail",
        "🍸 cocktail classico",
    }:
        return "Cocktail"
    if low in {
        "ordinary drink",
        "ordinary",
        "drink ordinario",
        "drink tradizionale",
        "tradizionale",
        "🥃 ordinary drink",
        "🥃 drink tradizionale",
    }:
        return "Ordinary Drink"
    if low in {"shot", "shottino", "🥃 shot"}:
        return "Shot"
    if low in {"any", "qualsiasi", "indifferente", "tutti", "🤷 qualsiasi"}:
        return "Any"
    return None


def extract_cocktail_from_text(text: str, df: pd.DataFrame) -> Optional[str]:
    """Cerca un nome di cocktail nel testo libero (utile per nomi numerici/particolari come '410 Gone')."""
    if not text:
        return None
    stripped = text.strip()
    if not stripped or stripped.startswith("/"):
        return None
    low = stripped.lower()

    # 1. Cerca se uno qualsiasi dei nomi del dataset compare nel testo (ordinati dal più lungo)
    names_by_len = sorted(df["strDrink"].tolist(), key=len, reverse=True)
    for name in names_by_len:
        if len(name) < 2:
            continue
        pattern = r"(?<!\w)" + re.escape(name.lower()) + r"(?!\w)"
        if re.search(pattern, low):
            return name

    # 2. Altrimenti rimuove prefissi italiani comuni e restituisce il candidato per il fuzzy match
    candidate = re.sub(
        r"^(come si fa|come si prepara|come preparo|come fare|come faccio|ricetta|dimmi la ricetta|mi dai la ricetta|ingredienti|voglio fare|insegnami a fare)\s+",
        "",
        low,
    ).strip()
    candidate = re.sub(
        r"^(del|della|dello|dell'|di|il|lo|la|un|una|l')\s*",
        "",
        candidate,
    ).strip()
    candidate = re.sub(r"[?!.]+$", "", candidate).strip()
    return candidate if candidate else None


def format_cocktail_recipe(row: pd.Series, fuzzy_notice: str = "") -> str:
    """Formatta il messaggio completo della ricetta in italiano pulito (senza simboli Markdown)."""
    alc_label = ALCOHOLIC_IT_LABELS.get(
        row["strAlcoholic"].strip().lower(), row["strAlcoholic"]
    )
    cat_label = display_category_it(row["strCategory"])
    glass_label = GLASS_IT_LABELS.get(
        row["strGlass"].strip().lower(), row["strGlass"]
    )
    instructions = row["strInstructions"].strip()
    # Rimuove eventuali asterischi spuri presenti nei testi del dataset
    instructions = re.sub(r"\s*\*\s*", " ", instructions)
    instructions = re.sub(r"\s{2,}", " ", instructions).strip()

    return (
        f"{fuzzy_notice}"
        f"🍸 {row['strDrink']}\n"
        f"📂 Categoria: {cat_label} ({alc_label})\n"
        f"🥂 Bicchiere: {glass_label}\n\n"
        f"📝 Ingredienti:\n{row['recipe_formatted']}\n\n"
        f"👨‍🍳 Preparazione:\n{instructions}"
    )


class ActionAskCocktailRecipe(Action):
    """Restituisce ricetta dettagliata in italiano e foto di un cocktail (con fuzzy matching)."""

    def name(self) -> Text:
        return "action_ask_cocktail_recipe"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> List[Dict[Text, Any]]:
        df = load_drinks_df()
        cocktail_name = tracker.get_slot("cocktail_name")

        # Fallback 1: recupera l'entità direttamente dall'ultimo messaggio
        if not cocktail_name:
            entities = tracker.latest_message.get("entities", [])
            for ent in entities:
                if ent.get("entity") == "cocktail_name":
                    cocktail_name = ent.get("value")
                    break

        # Fallback 2: estrai dal testo libero (es. "Come si fa il 410 Gone?")
        if not cocktail_name:
            raw_text = tracker.latest_message.get("text", "")
            cocktail_name = extract_cocktail_from_text(raw_text, df)

        if not cocktail_name:
            dispatcher.utter_message(
                text=(
                    "Di quale cocktail vuoi conoscere la ricetta?\n"
                    "Scrivimi pure il nome oppure scegli uno dei grandi classici qui sotto:"
                ),
                buttons=CLASSIC_RECIPES_BUTTONS,
                button_type="vertical",
            )
            return [SlotSet("cocktail_name", None)]

        query = cocktail_name.strip().lower()

        # 1. Match esatto (case-insensitive)
        exact = df[df["strDrink"].str.lower() == query]
        fuzzy_notice = ""

        if not exact.empty:
            row = exact.iloc[0]
        else:
            # 1b. Controlla se nel testo intero c'è un nome esatto
            raw_text = tracker.latest_message.get("text", "")
            full_match_name = extract_cocktail_from_text(raw_text, df)
            exact_full = (
                df[df["strDrink"].str.lower() == full_match_name.lower()]
                if full_match_name
                else pd.DataFrame()
            )
            if not exact_full.empty:
                row = exact_full.iloc[0]
            else:
                # 2. Fuzzy matching con rapidfuzz (soglia >= 75)
                all_names = df["strDrink"].tolist()
                best = process.extractOne(
                    cocktail_name.strip(),
                    all_names,
                    scorer=fuzz.WRatio,
                    score_cutoff=75,
                )
                if best is None:
                    dispatcher.utter_message(
                        text=(
                            f"Mi dispiace, non ho trovato nessun cocktail chiamato \"{cocktail_name}\" "
                            "nel mio ricettario.\n"
                            "Prova a controllare il nome oppure scegli cosa fare qui sotto:"
                        ),
                        buttons=[
                            {"title": "📖 Scegli un grande classico", "payload": "/ask_cocktail_recipe"},
                            {"title": "🎲 Consigliami un cocktail", "payload": "/start_recommendation"},
                            {"title": "🏠 Torna al menu", "payload": "/greet"},
                        ],
                        button_type="vertical",
                    )
                    return [SlotSet("cocktail_name", None)]

                matched_name = best[0]
                row = df[df["strDrink"] == matched_name].iloc[0]
                fuzzy_notice = f"Forse intendevi {matched_name}? Ecco la ricetta!\n\n"

        thumb = row["strDrinkThumb"].strip()
        if thumb:
            dispatcher.utter_message(image=thumb)

        msg = format_cocktail_recipe(row, fuzzy_notice=fuzzy_notice)
        dispatcher.utter_message(
            text=msg,
            buttons=[
                {"title": "📖 Cerca un'altra ricetta", "payload": "/ask_cocktail_recipe"},
                {"title": "🎲 Consigliami un cocktail", "payload": "/start_recommendation"},
                {"title": "🏠 Torna al menu", "payload": "/greet"},
            ],
            button_type="vertical",
        )

        return [SlotSet("cocktail_name", None)]


class ActionAskBySpirit(Action):
    """Filtra i cocktail per distillato o ingrediente richiesto."""

    def name(self) -> Text:
        return "action_ask_by_spirit"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> List[Dict[Text, Any]]:
        spirit = tracker.get_slot("spirit")

        if not spirit:
            entities = tracker.latest_message.get("entities", [])
            for ent in entities:
                if ent.get("entity") == "ingredient":
                    spirit = ent.get("value")
                    break

        if not spirit:
            dispatcher.utter_message(
                text=(
                    "Con quale distillato o ingrediente vuoi preparare il tuo drink?\n"
                    "Scegli un'opzione qui sotto oppure scrivimi l'ingrediente che preferisci:"
                ),
                buttons=POPULAR_SPIRITS_BUTTONS,
                button_type="vertical",
            )
            return [SlotSet("spirit", None)]

        df = load_drinks_df()
        norm_spirit = normalize_ingredient(spirit)

        def has_ingredient(ing_str: str) -> bool:
            tokens = [t.strip() for t in ing_str.split("|") if t.strip()]
            return any(norm_spirit == tok or norm_spirit in tok for tok in tokens)

        matches = df[df["ingredients_list"].apply(has_ingredient)]

        if matches.empty:
            dispatcher.utter_message(
                text=(
                    f"Non ho trovato cocktail con \"{spirit}\" nel mio ricettario.\n"
                    "Prova a scegliere uno di questi distillati oppure scrivine un altro:"
                ),
                buttons=POPULAR_SPIRITS_BUTTONS,
                button_type="vertical",
            )
            return [SlotSet("spirit", None)]

        sample_size = min(5, len(matches))
        selected = matches.sample(n=sample_size)
        lines = [
            f"• {r['strDrink']} ({display_category_it(r['strCategory'])})"
            for _, r in selected.iterrows()
        ]

        header = (
            f"Ecco 1 cocktail a base di {spirit}:"
            if sample_size == 1
            else f"Ecco {sample_size} cocktail a base di {spirit} (su {len(matches)} disponibili):"
        )
        msg = (
            f"🥃 {header}\n\n"
            + "\n".join(lines)
            + "\n\nTocca un cocktail qui sotto per vedere subito la ricetta completa!"
        )

        buttons = [
            {"title": f"📖 {r['strDrink']}", "payload": make_recipe_payload(r["strDrink"])}
            for _, r in selected.iterrows()
        ]
        if len(matches) > sample_size:
            buttons.append(
                {"title": f"🔄 Mostrami altri con {spirit}", "payload": make_spirit_payload(spirit)}
            )
        buttons.append({"title": "⬅️ Cambia distillato", "payload": "/ask_by_spirit"})
        buttons.append({"title": "🏠 Torna al menu", "payload": "/greet"})

        dispatcher.utter_message(
            text=msg,
            buttons=buttons,
            button_type="vertical",
        )
        return [SlotSet("spirit", None)]


class ActionAskMocktails(Action):
    """Restituisce 5 cocktail analcolici (mocktail) con foto e bottoni ricetta."""

    def name(self) -> Text:
        return "action_ask_mocktails"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> List[Dict[Text, Any]]:
        df = load_drinks_df()
        mocktails = df[df["strAlcoholic"].str.lower() == "non alcoholic"]

        if mocktails.empty:
            dispatcher.utter_message(
                text="Al momento non ho cocktail analcolici nel ricettario.",
                buttons=MAIN_MENU_BUTTONS,
                button_type="vertical",
            )
            return []

        sample_size = min(5, len(mocktails))
        selected = mocktails.sample(n=sample_size)
        first_drink = selected.iloc[0]

        first_thumb = first_drink["strDrinkThumb"].strip()
        if first_thumb:
            dispatcher.utter_message(image=first_thumb)

        lines = [
            f"• {r['strDrink']} ({display_category_it(r['strCategory'])}, {format_ingredients_count(int(r['ingredients_count']))})"
            for _, r in selected.iterrows()
        ]
        msg = (
            f"🍹 Ecco {sample_size} cocktail analcolici per te (in foto: {first_drink['strDrink']}):\n\n"
            + "\n".join(lines)
            + "\n\nTocca quello che ti ispira di più per leggere la ricetta!"
        )

        buttons = [
            {"title": f"📖 {r['strDrink']}", "payload": make_recipe_payload(r["strDrink"])}
            for _, r in selected.iterrows()
        ]
        buttons.append({"title": "🔄 Mostrami altri analcolici", "payload": "/ask_mocktails"})
        buttons.append({"title": "🏠 Torna al menu", "payload": "/greet"})

        dispatcher.utter_message(
            text=msg,
            buttons=buttons,
            button_type="vertical",
        )
        return []


class ActionRandomCocktail(Action):
    """Estrae un cocktail casuale dal catalogo e ne mostra ricetta e foto."""

    def name(self) -> Text:
        return "action_random_cocktail"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> List[Dict[Text, Any]]:
        df = load_drinks_df()
        if df.empty:
            dispatcher.utter_message(
                text="Al momento il ricettario è vuoto.",
                buttons=MAIN_MENU_BUTTONS,
                button_type="vertical",
            )
            return []

        row = df.sample(n=1).iloc[0]
        thumb = row["strDrinkThumb"].strip()
        if thumb:
            dispatcher.utter_message(image=thumb)

        msg = format_cocktail_recipe(
            row,
            fuzzy_notice="🎰 Ecco la mia scelta a sorpresa per te!\n\n",
        )
        dispatcher.utter_message(
            text=msg,
            buttons=[
                {"title": "🔄 Estrai un altro cocktail", "payload": "/ask_random_cocktail"},
                {"title": "🏠 Torna al menu", "payload": "/greet"},
            ],
            button_type="vertical",
        )
        return []


class ValidatePantryMatchForm(FormValidationAction):
    """Valida gli slot del Form 1 (pantry_match_form)."""

    def name(self) -> Text:
        return "validate_pantry_match_form"

    def validate_user_ingredients(
        self,
        slot_value: Any,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> Dict[Text, Any]:
        raw_text = str(slot_value or "").strip()
        if not raw_text or raw_text.isdigit():
            dispatcher.utter_message(
                text=(
                    "Inserisci almeno un ingrediente valido (non solo numeri), "
                    "separandoli con una virgola. Per esempio: gin, tonica, limone."
                )
            )
            return {"user_ingredients": None}

        parsed = parse_user_ingredients(raw_text)
        if not parsed:
            dispatcher.utter_message(
                text=(
                    "Non sono riuscito a riconoscere gli ingredienti. "
                    "Prova a scriverli separati da una virgola, per esempio: rum bianco, menta, lime, zucchero."
                )
            )
            return {"user_ingredients": None}

        return {"user_ingredients": "|".join(parsed)}

    def validate_is_alcoholic(
        self,
        slot_value: Any,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> Dict[Text, Any]:
        if is_back_command(slot_value):
            return {"user_ingredients": None, "is_alcoholic": None}

        normalized = normalize_alcoholic_choice(slot_value, allow_any=True)
        if not normalized:
            dispatcher.utter_message(
                text="Scegli una delle opzioni qui sotto: Alcolico, Analcolico oppure Indifferente."
            )
            return {"is_alcoholic": None}
        return {"is_alcoholic": normalized}


class ActionSubmitPantryMatch(Action):
    """Algoritmo di set-matching tra ingredienti dell'utente e ricette del dataset."""

    def name(self) -> Text:
        return "action_submit_pantry_match"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> List[Dict[Text, Any]]:
        user_ing_str = tracker.get_slot("user_ingredients") or ""
        is_alcoholic = tracker.get_slot("is_alcoholic") or "Any"

        user_set: Set[str] = {
            t.strip().lower() for t in user_ing_str.split("|") if t.strip()
        }
        if not user_set:
            dispatcher.utter_message(
                text="Non ho ricevuto ingredienti validi. Riproviamo!",
                buttons=[
                    {"title": "🔄 Riprova con i miei ingredienti", "payload": "/start_pantry_match"},
                    {"title": "🏠 Torna al menu", "payload": "/greet"},
                ],
                button_type="vertical",
            )
            return [
                SlotSet("user_ingredients", None),
                SlotSet("is_alcoholic", None),
            ]

        df = load_drinks_df()
        if is_alcoholic != "Any":
            df = df[df["strAlcoholic"].str.lower() == is_alcoholic.lower()]

        if df.empty:
            dispatcher.utter_message(
                text="Non ho trovato nessun cocktail con i filtri che hai scelto.",
                buttons=[
                    {"title": "🔄 Prova con altri ingredienti", "payload": "/start_pantry_match"},
                    {"title": "🏠 Torna al menu", "payload": "/greet"},
                ],
                button_type="vertical",
            )
            return [
                SlotSet("user_ingredients", None),
                SlotSet("is_alcoholic", None),
            ]

        results = []
        for _, row in df.iterrows():
            recipe_set: Set[str] = {
                t.strip().lower()
                for t in row["ingredients_list"].split("|")
                if t.strip()
            }
            if not recipe_set:
                continue

            # Gli ingredienti base come ghiaccio/acqua non penalizzano il match se non inseriti
            core_recipe_set = recipe_set - PANTRY_STAPLES
            eval_set = core_recipe_set if core_recipe_set else recipe_set

            matched = {ing for ing in eval_set if user_has_recipe_ingredient(user_set, ing)}
            missing = eval_set - matched
            match_pct = (len(matched) / len(eval_set)) * 100.0

            if match_pct > 0:
                results.append(
                    {
                        "name": row["strDrink"],
                        "category": row["strCategory"],
                        "thumb": row["strDrinkThumb"].strip(),
                        "match_pct": match_pct,
                        "matched": sorted(matched),
                        "missing": sorted(missing),
                    }
                )

        results.sort(key=lambda x: (-x["match_pct"], len(x["missing"]), x["name"]))
        top3 = results[:3]

        user_ing_it = ", ".join(display_ingredient_it(i) for i in sorted(user_set))

        if not top3:
            dispatcher.utter_message(
                text=(
                    f"😔 Con gli ingredienti che hai inserito ({user_ing_it}) "
                    "non ho trovato nessun cocktail nel mio ricettario.\n"
                    "Prova ad aggiungere qualche altro ingrediente o un distillato di base!"
                ),
                buttons=[
                    {"title": "🔄 Inserisci altri ingredienti", "payload": "/start_pantry_match"},
                    {"title": "🎲 Consigliami un cocktail", "payload": "/start_recommendation"},
                    {"title": "🏠 Torna al menu", "payload": "/greet"},
                ],
                button_type="vertical",
            )
            return [
                SlotSet("user_ingredients", None),
                SlotSet("is_alcoholic", None),
            ]

        if top3[0]["thumb"]:
            dispatcher.utter_message(image=top3[0]["thumb"])

        lines = [
            f"🔎 Ecco i migliori cocktail con i tuoi ingredienti ({user_ing_it}):\n"
        ]
        for item in top3:
            missing_it = [display_ingredient_it(m) for m in item["missing"]]
            pct = item["match_pct"]
            if len(missing_it) == 0:
                lines.append(f"✅ {item['name']} — Hai già tutto per prepararlo subito! (100%)")
            elif len(missing_it) == 1:
                lines.append(
                    f"🛒 {item['name']} ({pct:.0f}%) — Ti manca solo: {missing_it[0]}"
                )
            else:
                lines.append(
                    f"🍸 {item['name']} ({pct:.0f}%) — Ti mancano: {', '.join(missing_it)}"
                )

        lines.append("\nTocca un cocktail qui sotto per vedere dosi e preparazione!")

        buttons = [
            {"title": f"📖 {item['name']}", "payload": make_recipe_payload(item["name"])}
            for item in top3
        ]
        buttons.append({"title": "🔄 Inserisci altri ingredienti", "payload": "/start_pantry_match"})
        buttons.append({"title": "🏠 Torna al menu", "payload": "/greet"})

        dispatcher.utter_message(
            text="\n".join(lines),
            buttons=buttons,
            button_type="vertical",
        )

        return [
            SlotSet("user_ingredients", None),
            SlotSet("is_alcoholic", None),
        ]


class ValidateRecommendCocktailForm(FormValidationAction):
    """Valida gli slot del Form 2 (recommend_cocktail_form)."""

    def name(self) -> Text:
        return "validate_recommend_cocktail_form"

    def validate_is_alcoholic(
        self,
        slot_value: Any,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> Dict[Text, Any]:
        normalized = normalize_alcoholic_choice(slot_value, allow_any=False)
        if not normalized:
            dispatcher.utter_message(
                text="Scegli pure qui sotto se lo preferisci Alcolico oppure Analcolico."
            )
            return {"is_alcoholic": None}
        return {"is_alcoholic": normalized}

    def validate_category(
        self,
        slot_value: Any,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> Dict[Text, Any]:
        if is_back_command(slot_value):
            return {"is_alcoholic": None, "category": None}

        normalized = normalize_category_choice(slot_value)
        if not normalized:
            dispatcher.utter_message(
                text=(
                    "Non ho riconosciuto questa categoria. "
                    "Scegli una delle opzioni qui sotto: Cocktail classico, Drink tradizionale, Shot oppure Qualsiasi."
                )
            )
            return {"category": None}
        return {"category": normalized}

    def validate_max_ingredients(
        self,
        slot_value: Any,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> Dict[Text, Any]:
        if is_back_command(slot_value):
            return {"category": None, "max_ingredients": None}

        raw_str = str(slot_value or "").strip()

        match = re.fullmatch(r"\d+", raw_str)
        if not match:
            try:
                fval = float(raw_str)
                if fval.is_integer():
                    num = int(fval)
                else:
                    raise ValueError
            except ValueError:
                dispatcher.utter_message(
                    text=(
                        "Scrivi un numero intero da 2 a 15 (per esempio 4), "
                        "oppure tocca uno dei tasti qui sotto."
                    )
                )
                return {"max_ingredients": None}
        else:
            num = int(match.group(0))

        if num < 2 or num > 15:
            dispatcher.utter_message(
                text=(
                    f"Il numero {num} non va bene: "
                    "scegli un numero compreso tra 2 e 15 oppure usa i tasti qui sotto."
                )
            )
            return {"max_ingredients": None}

        return {"max_ingredients": float(num)}


class ActionSubmitRecommendCocktail(Action):
    """Restituisce fino a 5 cocktail consigliati in base ai criteri del Form 2."""

    def name(self) -> Text:
        return "action_submit_recommend_cocktail"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> List[Dict[Text, Any]]:
        is_alcoholic = tracker.get_slot("is_alcoholic") or "Alcoholic"
        category = tracker.get_slot("category") or "Any"
        max_ing_val = tracker.get_slot("max_ingredients")
        max_ingredients = int(float(max_ing_val)) if max_ing_val is not None else 15

        df = load_drinks_df()
        filtered = df[df["strAlcoholic"].str.lower() == is_alcoholic.lower()]

        if category != "Any":
            filtered = filtered[filtered["strCategory"].str.lower() == category.lower()]

        filtered = filtered[filtered["ingredients_count"] <= max_ingredients]

        alc_plural = ALCOHOLIC_PLURAL_IT.get(is_alcoholic.lower(), is_alcoholic.lower())
        cat_label = display_category_it(category)
        cat_desc = "tutte le categorie" if category == "Any" else f"categoria {cat_label}"

        if filtered.empty:
            dispatcher.utter_message(
                text=(
                    f"😔 Non ho trovato cocktail {alc_plural} ({cat_desc}) "
                    f"con al massimo {format_ingredients_count(max_ingredients)}.\n"
                    "Prova a cambiare qualche preferenza!"
                ),
                buttons=[
                    {"title": "🔄 Riprova con altri filtri", "payload": "/start_recommendation"},
                    {"title": "🏠 Torna al menu", "payload": "/greet"},
                ],
                button_type="vertical",
            )
            return [
                SlotSet("is_alcoholic", None),
                SlotSet("category", None),
                SlotSet("max_ingredients", None),
            ]

        sample_size = min(5, len(filtered))
        selected = filtered.sample(n=sample_size)
        first_drink = selected.iloc[0]

        first_thumb = first_drink["strDrinkThumb"].strip()
        if first_thumb:
            dispatcher.utter_message(image=first_thumb)

        lines = [
            f"• {r['strDrink']} ({display_category_it(r['strCategory'])}, {format_ingredients_count(int(r['ingredients_count']))})"
            for _, r in selected.iterrows()
        ]
        intro = (
            f"🍸 Ecco 1 cocktail consigliato per te ({alc_plural}, {cat_desc}, massimo {format_ingredients_count(max_ingredients)}):"
            if sample_size == 1
            else f"🍸 Ecco {sample_size} cocktail {alc_plural} consigliati per te ({cat_desc}, massimo {format_ingredients_count(max_ingredients)} — in foto: {first_drink['strDrink']}):"
        )
        msg = (
            f"{intro}\n\n"
            + "\n".join(lines)
            + "\n\nTocca un drink qui sotto per vedere la ricetta completa!"
        )

        buttons = [
            {"title": f"📖 {r['strDrink']}", "payload": make_recipe_payload(r["strDrink"])}
            for _, r in selected.iterrows()
        ]
        buttons.append({"title": "🔄 Nuova ricerca consigliata", "payload": "/start_recommendation"})
        buttons.append({"title": "🏠 Torna al menu", "payload": "/greet"})

        dispatcher.utter_message(
            text=msg,
            buttons=buttons,
            button_type="vertical",
        )

        return [
            SlotSet("is_alcoholic", None),
            SlotSet("category", None),
            SlotSet("max_ingredients", None),
        ]


class ActionDefaultFallback(Action):
    """Gestisce il fallback contando gli errori consecutivi, salvando eventuali nomi di cocktail non riconosciuti."""

    def name(self) -> Text:
        return "action_default_fallback"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> List[Dict[Text, Any]]:
        raw_text = tracker.latest_message.get("text", "")
        if raw_text and not raw_text.strip().startswith("/"):
            df = load_drinks_df()
            names_by_len = sorted(df["strDrink"].tolist(), key=len, reverse=True)
            low = raw_text.strip().lower()
            for name in names_by_len:
                if len(name) < 2:
                    continue
                if re.search(r"(?<!\w)" + re.escape(name.lower()) + r"(?!\w)", low):
                    row = df[df["strDrink"] == name].iloc[0]
                    thumb = row["strDrinkThumb"].strip()
                    if thumb:
                        dispatcher.utter_message(image=thumb)
                    dispatcher.utter_message(
                        text=format_cocktail_recipe(row),
                        buttons=[
                            {"title": "📖 Cerca un'altra ricetta", "payload": "/ask_cocktail_recipe"},
                            {"title": "🎲 Consigliami un cocktail", "payload": "/start_recommendation"},
                            {"title": "🏠 Torna al menu", "payload": "/greet"},
                        ],
                        button_type="vertical",
                    )
                    return [SlotSet("fallback_count", 0.0)]

        current_count = tracker.get_slot("fallback_count") or 0.0
        new_count = float(current_count) + 1.0

        if new_count < 3.0:
            dispatcher.utter_message(
                text=(
                    "🤔 Non ho capito bene cosa intendi.\n"
                    "Prova a riformulare la richiesta oppure scegli una delle opzioni qui sotto:"
                ),
                buttons=[
                    {"title": "ℹ️ Scopri cosa so fare", "payload": "/ask_capabilities"},
                    {"title": "🏠 Torna al menu principale", "payload": "/greet"},
                ],
                button_type="vertical",
            )
            return [SlotSet("fallback_count", new_count), UserUtteranceReverted()]

        dispatcher.utter_message(
            text=(
                "😅 Sembra che stiamo facendo un po' fatica a capirci! "
                "Ripartiamo da zero così ti aiuto subito.\n\n"
                "Scegli pure qui sotto cosa vuoi fare:"
            ),
            buttons=MAIN_MENU_BUTTONS,
            button_type="vertical",
        )
        return [SlotSet("fallback_count", 0.0)]


class ActionResetSlots(Action):
    """Resetta tutti gli slot per garantire sessioni pulite."""

    def name(self) -> Text:
        return "action_reset_slots"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> List[Dict[Text, Any]]:
        return [AllSlotsReset(), SlotSet("fallback_count", 0.0)]
