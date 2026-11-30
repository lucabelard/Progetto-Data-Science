"""
Custom Actions e FormValidationActions per BarmanBot (Rasa 3.6 + Telegram).
"""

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


def normalize_ingredient(raw: str) -> str:
    """Normalizza un singolo ingrediente traducendolo ITA -> ENG se presente."""
    cleaned = raw.strip().lower()
    # Rimuove eventuali articoli/prefissi comuni italiani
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
    # Rimuove frasi introduttive
    s = re.sub(
        r"^(ciao\s*,?\s*)?(in casa\s+)?(ho|abbiamo|dispongo di|posseggo)\s+",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    # Splitta su virgole, punto e virgola, a capo o congiunzione " e " / " ed "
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
        "🤷 indifferente",
    }:
        return "Any"
    return None


def normalize_category_choice(value: Any) -> Optional[str]:
    """Normalizza la scelta della categoria del drink."""
    if not value:
        return None
    low = str(value).strip().lower()
    if low in {"cocktail", "classico", "classico/cocktail", "🍸 classico/cocktail"}:
        return "Cocktail"
    if low in {"ordinary drink", "ordinary", "drink ordinario", "🥃 ordinary drink"}:
        return "Ordinary Drink"
    if low in {"shot", "shottino", "🥃 shot"}:
        return "Shot"
    if low in {"any", "qualsiasi", "indifferente", "tutti", "🤷 qualsiasi"}:
        return "Any"
    return None


# Traduzioni ENG -> ITA per etichette alcolico e bicchieri
ALCOHOLIC_IT_LABELS: Dict[str, str] = {
    "alcoholic": "Alcolico",
    "non alcoholic": "Analcolico",
    "optional alcohol": "Alcol opzionale",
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


def extract_cocktail_from_text(text: str, df: pd.DataFrame) -> Optional[str]:
    """Cerca un nome di cocktail nel testo libero (utile per nomi numerici/particolari come '410 Gone')."""
    if not text:
        return None
    low = text.strip().lower()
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
    """Formatta il messaggio completo della ricetta in italiano."""
    alc_label = ALCOHOLIC_IT_LABELS.get(
        row["strAlcoholic"].strip().lower(), row["strAlcoholic"]
    )
    glass_label = GLASS_IT_LABELS.get(
        row["strGlass"].strip().lower(), row["strGlass"]
    )
    return (
        f"{fuzzy_notice}"
        f"🍸 **{row['strDrink']}**\n"
        f"📂 **Categoria:** {row['strCategory']} ({alc_label})\n"
        f"🥂 **Bicchiere:** {glass_label}\n\n"
        f"📝 **Ingredienti:**\n{row['recipe_formatted']}\n\n"
        f"👨‍🍳 **Preparazione:**\n{row['strInstructions']}"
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
                text="Di quale cocktail vuoi conoscere la ricetta? Dimmi il nome (es. *Mojito*, *Negroni*, *Margarita*)."
            )
            return [SlotSet("cocktail_name", None)]

        query = cocktail_name.strip().lower()

        # 1. Match esatto (case-insensitive)
        exact = df[df["strDrink"].str.lower() == query]
        fuzzy_notice = ""

        if not exact.empty:
            row = exact.iloc[0]
        else:
            # 1b. Controlla se nel testo intero c'è un nome esatto (es. DIET ha estratto solo "Gone" invece di "410 Gone")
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
                            f"Mi dispiace, non ho trovato nessun cocktail chiamato **{cocktail_name}** "
                            "nel mio ricettario. Prova a controllare il nome o chiedimi un consiglio!"
                        )
                    )
                    return [SlotSet("cocktail_name", None)]

                matched_name = best[0]
                row = df[df["strDrink"] == matched_name].iloc[0]
                fuzzy_notice = f"Forse intendevi **{matched_name}**? Ecco la ricetta:\n\n"

        msg = format_cocktail_recipe(row, fuzzy_notice=fuzzy_notice)
        dispatcher.utter_message(text=msg)

        thumb = row["strDrinkThumb"].strip()
        if thumb:
            dispatcher.utter_message(image=thumb)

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
                text="Con quale distillato o ingrediente vorresti preparare un cocktail? (es. *gin*, *vodka*, *rum*, *tequila*)"
            )
            return [SlotSet("spirit", None)]

        df = load_drinks_df()
        norm_spirit = normalize_ingredient(spirit)

        # Cerca corrispondenza esatta nei token di ingredients_list o come sottostringa
        def has_ingredient(ing_str: str) -> bool:
            tokens = [t.strip() for t in ing_str.split("|") if t.strip()]
            return any(norm_spirit == tok or norm_spirit in tok for tok in tokens)

        matches = df[df["ingredients_list"].apply(has_ingredient)]

        if matches.empty:
            dispatcher.utter_message(
                text=(
                    f"Non ho trovato cocktail con **{spirit}** nel mio ricettario. "
                    "Prova con un altro distillato o ingrediente (es. *gin*, *vodka*, *rum*, *whiskey*)."
                )
            )
            return [SlotSet("spirit", None)]

        sample_size = min(5, len(matches))
        selected = matches.sample(n=sample_size)
        lines = [
            f"- **{r['strDrink']}** _({r['strCategory']})_"
            for _, r in selected.iterrows()
        ]
        msg = (
            f"Ecco {sample_size} cocktail a base di **{spirit}** (su {len(matches)} disponibili):\n\n"
            + "\n".join(lines)
            + "\n\nChiedimi pure *\"Come si fa il <nome>?\"* per la ricetta completa!"
        )
        dispatcher.utter_message(text=msg)
        return [SlotSet("spirit", None)]


class ActionAskMocktails(Action):
    """Restituisce 5 cocktail analcolici (mocktail) e la foto del primo."""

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
                text="Al momento non ho mocktail analcolici nel dataset."
            )
            return []

        sample_size = min(5, len(mocktails))
        selected = mocktails.sample(n=sample_size)
        lines = [
            f"- **{r['strDrink']}** _({r['strCategory']} — {r['ingredients_count']} ingredienti)_"
            for _, r in selected.iterrows()
        ]
        msg = (
            f"🍹 Ecco {sample_size} cocktail **analcolici (Mocktail)** per te:\n\n"
            + "\n".join(lines)
            + "\n\nChiedimi la ricetta di uno di questi se vuoi prepararlo!"
        )
        dispatcher.utter_message(text=msg)

        first_thumb = selected.iloc[0]["strDrinkThumb"].strip()
        if first_thumb:
            dispatcher.utter_message(image=first_thumb)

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
                    "⚠️ Inserisci almeno un ingrediente valido (non solo numeri), "
                    "separati da virgola. Esempio: *gin, tonica, limone*."
                )
            )
            return {"user_ingredients": None}

        parsed = parse_user_ingredients(raw_text)
        if not parsed:
            dispatcher.utter_message(
                text=(
                    "⚠️ Non sono riuscito a riconoscere ingredienti validi. "
                    "Prova a scriverli separati da virgola, es: *rum bianco, menta, lime, zucchero*."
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
        normalized = normalize_alcoholic_choice(slot_value, allow_any=True)
        if not normalized:
            dispatcher.utter_message(
                text="⚠️ Scegli una delle opzioni proposte: **Alcolico**, **Analcolico** oppure **Indifferente**."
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
                text="Non ho ricevuto ingredienti validi. Riproviamo!"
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
                text="Nessun cocktail trovato con i filtri selezionati."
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

            matched = recipe_set & user_set
            missing = recipe_set - user_set
            match_pct = (len(matched) / len(recipe_set)) * 100.0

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

        # Ordina per match_pct decrescente, poi per minor numero di ingredienti mancanti
        results.sort(key=lambda x: (-x["match_pct"], len(x["missing"]), x["name"]))
        top3 = results[:3]

        if not top3:
            dispatcher.utter_message(
                text=(
                    f"😔 Con gli ingredienti inseriti ({', '.join(sorted(user_set))}) "
                    "non ho trovato corrispondenze nel mio ricettario. "
                    "Prova ad aggiungere qualche altro ingrediente o un distillato base!"
                )
            )
            return [
                SlotSet("user_ingredients", None),
                SlotSet("is_alcoholic", None),
            ]

        lines = [
            f"🔎 **Risultati per i tuoi ingredienti** ({', '.join(sorted(user_set))}):\n"
        ]
        for item in top3:
            missing = item["missing"]
            pct = item["match_pct"]
            if len(missing) == 0:
                lines.append(f"✅ Puoi preparare subito: **{item['name']}**! (Match 100%)")
            elif len(missing) == 1:
                lines.append(
                    f"🛒 **{item['name']}** (Match {pct:.0f}%) — Ti manca solo: **{missing[0]}**"
                )
            else:
                missing_str = ", ".join(missing)
                lines.append(
                    f"🍸 **{item['name']}** (Match {pct:.0f}%) — Ti mancano: {missing_str}"
                )

        lines.append(
            "\nScrivi *\"Come si fa il <nome>?\"* per leggere ingredienti, dosi e preparazione!"
        )
        dispatcher.utter_message(text="\n".join(lines))

        # Invia la foto del miglior risultato trovato
        if top3[0]["thumb"]:
            dispatcher.utter_message(image=top3[0]["thumb"])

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
                text="⚠️ Scegli se preferisci un drink **Alcolico** o **Analcolico**."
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
        normalized = normalize_category_choice(slot_value)
        if not normalized:
            dispatcher.utter_message(
                text=(
                    "⚠️ Categoria non valida. Scegli tra: **Cocktail**, "
                    "**Ordinary Drink**, **Shot** oppure **Qualsiasi**."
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
        raw_str = str(slot_value or "").strip()

        # Accetta solo un numero intero puro (o estratto dall'entità) compreso tra 2 e 15
        match = re.fullmatch(r"\d+", raw_str)
        if not match:
            # Verifica se è un float intero tipo "4.0" già convertito da Rasa
            try:
                fval = float(raw_str)
                if fval.is_integer():
                    num = int(fval)
                else:
                    raise ValueError
            except ValueError:
                dispatcher.utter_message(
                    text=(
                        "⚠️ Valore non valido! Inserisci un **numero intero tra 2 e 15** "
                        "(es. `4`)."
                    )
                )
                return {"max_ingredients": None}
        else:
            num = int(match.group(0))

        if num < 2 or num > 15:
            dispatcher.utter_message(
                text=(
                    f"⚠️ Il numero `{num}` è fuori intervallo! "
                    "Inserisci un numero intero compreso tra **2** e **15**."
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

        if filtered.empty:
            dispatcher.utter_message(
                text=(
                    f"😔 Non ho trovato cocktail **{is_alcoholic}** "
                    f"(categoria: *{category}*) con al massimo **{max_ingredients}** ingredienti. "
                    "Prova a rilassare uno dei filtri!"
                )
            )
            return [
                SlotSet("is_alcoholic", None),
                SlotSet("category", None),
                SlotSet("max_ingredients", None),
            ]

        sample_size = min(5, len(filtered))
        selected = filtered.sample(n=sample_size)
        lines = [
            f"- **{r['strDrink']}** — _{r['strCategory']}_ ({r['ingredients_count']} ingredienti)"
            for _, r in selected.iterrows()
        ]
        msg = (
            f"🍸 Ecco {sample_size} cocktail consigliati per te "
            f"({is_alcoholic}, categoria: {category}, max {max_ingredients} ingredienti):\n\n"
            + "\n".join(lines)
            + "\n\nChiedimi *\"Come si fa il <nome>?\"* per vedere la ricetta completa!"
        )
        dispatcher.utter_message(text=msg)

        first_thumb = selected.iloc[0]["strDrinkThumb"].strip()
        if first_thumb:
            dispatcher.utter_message(image=first_thumb)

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
        # Controlla se il messaggio contiene comunque il nome esatto di un cocktail nel dataset
        raw_text = tracker.latest_message.get("text", "")
        if raw_text:
            df = load_drinks_df()
            names_by_len = sorted(df["strDrink"].tolist(), key=len, reverse=True)
            low = raw_text.strip().lower()
            for name in names_by_len:
                if len(name) < 2:
                    continue
                if re.search(r"(?<!\w)" + re.escape(name.lower()) + r"(?!\w)", low):
                    row = df[df["strDrink"] == name].iloc[0]
                    dispatcher.utter_message(text=format_cocktail_recipe(row))
                    thumb = row["strDrinkThumb"].strip()
                    if thumb:
                        dispatcher.utter_message(image=thumb)
                    return [SlotSet("fallback_count", 0.0)]

        current_count = tracker.get_slot("fallback_count") or 0.0
        new_count = float(current_count) + 1.0

        if new_count < 3.0:
            dispatcher.utter_message(
                text=(
                    "🤔 Non ho capito bene cosa intendi. Puoi riformulare? "
                    "(Puoi chiedermi una ricetta, cocktail per distillato, mocktail o cosa preparare con ciò che hai in casa.)"
                )
            )
            return [SlotSet("fallback_count", new_count), UserUtteranceReverted()]

        # Al 3° fallback consecutivo, resetta gentilmente e mostra un promemoria
        dispatcher.utter_message(
            text=(
                "😅 Sembra che stiamo facendo fatica a capirci! Riparto da zero per aiutarti meglio.\n\n"
                "Ecco cosa puoi chiedermi:\n"
                "• *\"Come si fa il Mojito?\"*\n"
                "• *\"Che cocktail posso fare con il gin?\"*\n"
                "• *\"Dammi dei cocktail analcolici\"*\n"
                "• *\"Cosa posso preparare con quello che ho in casa?\"*\n"
                "• *\"Consigliami un cocktail\"*"
            )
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
