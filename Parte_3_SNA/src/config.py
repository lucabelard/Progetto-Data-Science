"""
Configurazione centralizzata per il progetto di Social Network Analysis (OpenFlights).
Gestisce percorsi, palette colori coerente con il tema LaTeX Deep Navy e mappature geografiche.
"""

from pathlib import Path

# =========================================================================
# PERCORSI DEL PROGETTO
# =========================================================================
ROOT_DIR = Path(__file__).resolve().parents[2]
SNA_DIR = ROOT_DIR / "Parte_3_SNA"
RAW_DIR = ROOT_DIR / "network.csv"
OUTPUTS_DIR = SNA_DIR / "outputs"
FIGURES_DIR = SNA_DIR / "figures"
RELAZIONE_DIR = ROOT_DIR / "Relazione Social Network Analysis"

CHAPTER_IMG_DIRS = {
    i: RELAZIONE_DIR / f"capitolo{i}" / "img" for i in range(1, 6)
}

for _d in [OUTPUTS_DIR, FIGURES_DIR, *CHAPTER_IMG_DIRS.values()]:
    _d.mkdir(parents=True, exist_ok=True)

# =========================================================================
# PARAMETRI DI RIPRODUCIBILITÀ
# =========================================================================
RANDOM_SEED = 42
GPG_DELTAS = [0.25, 0.50, 0.75]

# =========================================================================
# PALETTE COLORI (coordinata con Deep Navy & Steel Blue di main.tex)
# =========================================================================
PALETTE = {
    "navy": "#1A365D",
    "steel": "#2B6CB0",
    "sky": "#60A5FA",
    "slate": "#4A5568",
    "light_bg": "#F7FAFC",
    "grid": "#CBD5E1",
    "amber": "#D97706",
    "crimson": "#DC2626",
    "teal": "#0D9488",
    "purple": "#7C3AED",
    "emerald": "#059669",
    "dark_map_bg": "#0B192C",
}

REGION_COLORS = {
    "Europa": "#2B6CB0",
    "Nord America": "#D97706",
    "America Latina": "#059669",
    "Asia": "#DC2626",
    "Medio Oriente": "#7C3AED",
    "Africa": "#EA580C",
    "Oceania": "#0891B2",
}

# =========================================================================
# MAPPATURA COMPLETA DEI 225 PAESI OPENFLIGHTS -> 7 MACRO-REGIONI
# =========================================================================
EUROPE_COUNTRIES = {
    "Albania", "Austria", "Belarus", "Belgium", "Bosnia and Herzegovina",
    "Bulgaria", "Croatia", "Cyprus", "Czech Republic", "Denmark", "Estonia",
    "Faroe Islands", "Finland", "France", "Germany", "Gibraltar", "Greece",
    "Guernsey", "Hungary", "Iceland", "Ireland", "Isle of Man", "Italy",
    "Jersey", "Latvia", "Lithuania", "Luxembourg", "Macedonia", "Malta",
    "Moldova", "Montenegro", "Netherlands", "Norway", "Poland", "Portugal",
    "Romania", "Serbia", "Slovakia", "Slovenia", "Spain", "Sweden",
    "Switzerland", "Ukraine", "United Kingdom",
}

# Russia e Turchia incluse in Europa/Eurasia nella macro-regione Europa
# ma escluse dal sottografo Europa geografico-UE/SEE per evitare l'estensione transiberiana
MACRO_REGION_MAP = {
    # Europa (+ Russia, Turchia, Caucaso)
    **{c: "Europa" for c in EUROPE_COUNTRIES},
    "Russia": "Europa",
    "Turkey": "Europa",
    "Armenia": "Europa",
    "Azerbaijan": "Europa",
    "Georgia": "Europa",
    # Nord America (+ Groenlandia, Bermuda, Saint Pierre)
    "United States": "Nord America",
    "Canada": "Nord America",
    "Greenland": "Nord America",
    "Bermuda": "Nord America",
    "Saint Pierre and Miquelon": "Nord America",
    # America Latina e Caraibi
    "Anguilla": "America Latina",
    "Antigua and Barbuda": "America Latina",
    "Argentina": "America Latina",
    "Aruba": "America Latina",
    "Bahamas": "America Latina",
    "Barbados": "America Latina",
    "Belize": "America Latina",
    "Bolivia": "America Latina",
    "Brazil": "America Latina",
    "British Virgin Islands": "America Latina",
    "Cayman Islands": "America Latina",
    "Chile": "America Latina",
    "Colombia": "America Latina",
    "Costa Rica": "America Latina",
    "Cuba": "America Latina",
    "Dominica": "America Latina",
    "Dominican Republic": "America Latina",
    "Ecuador": "America Latina",
    "El Salvador": "America Latina",
    "Falkland Islands": "America Latina",
    "French Guiana": "America Latina",
    "Grenada": "America Latina",
    "Guadeloupe": "America Latina",
    "Guatemala": "America Latina",
    "Guyana": "America Latina",
    "Haiti": "America Latina",
    "Honduras": "America Latina",
    "Jamaica": "America Latina",
    "Martinique": "America Latina",
    "Mexico": "America Latina",
    "Netherlands Antilles": "America Latina",
    "Nicaragua": "America Latina",
    "Panama": "America Latina",
    "Paraguay": "America Latina",
    "Peru": "America Latina",
    "Puerto Rico": "America Latina",
    "Saint Kitts and Nevis": "America Latina",
    "Saint Lucia": "America Latina",
    "Saint Vincent and the Grenadines": "America Latina",
    "Suriname": "America Latina",
    "Trinidad and Tobago": "America Latina",
    "Turks and Caicos Islands": "America Latina",
    "Uruguay": "America Latina",
    "Venezuela": "America Latina",
    "Virgin Islands": "America Latina",
    # Medio Oriente
    "Bahrain": "Medio Oriente",
    "Iran": "Medio Oriente",
    "Iraq": "Medio Oriente",
    "Israel": "Medio Oriente",
    "Jordan": "Medio Oriente",
    "Kuwait": "Medio Oriente",
    "Lebanon": "Medio Oriente",
    "Oman": "Medio Oriente",
    "Qatar": "Medio Oriente",
    "Saudi Arabia": "Medio Oriente",
    "United Arab Emirates": "Medio Oriente",
    "Yemen": "Medio Oriente",
    # Asia
    "Afghanistan": "Asia",
    "Bangladesh": "Asia",
    "Bhutan": "Asia",
    "Brunei": "Asia",
    "Burma": "Asia",
    "Cambodia": "Asia",
    "China": "Asia",
    "East Timor": "Asia",
    "Hong Kong": "Asia",
    "India": "Asia",
    "Indonesia": "Asia",
    "Japan": "Asia",
    "Kazakhstan": "Asia",
    "Kyrgyzstan": "Asia",
    "Laos": "Asia",
    "Macau": "Asia",
    "Malaysia": "Asia",
    "Maldives": "Asia",
    "Mongolia": "Asia",
    "Nepal": "Asia",
    "North Korea": "Asia",
    "Pakistan": "Asia",
    "Philippines": "Asia",
    "Singapore": "Asia",
    "South Korea": "Asia",
    "Sri Lanka": "Asia",
    "Taiwan": "Asia",
    "Tajikistan": "Asia",
    "Thailand": "Asia",
    "Turkmenistan": "Asia",
    "Uzbekistan": "Asia",
    "Vietnam": "Asia",
    # Africa
    "Algeria": "Africa",
    "Angola": "Africa",
    "Benin": "Africa",
    "Botswana": "Africa",
    "Burkina Faso": "Africa",
    "Burundi": "Africa",
    "Cameroon": "Africa",
    "Cape Verde": "Africa",
    "Central African Republic": "Africa",
    "Chad": "Africa",
    "Comoros": "Africa",
    "Congo (Brazzaville)": "Africa",
    "Congo (Kinshasa)": "Africa",
    "Cote d'Ivoire": "Africa",
    "Djibouti": "Africa",
    "Egypt": "Africa",
    "Equatorial Guinea": "Africa",
    "Eritrea": "Africa",
    "Ethiopia": "Africa",
    "Gabon": "Africa",
    "Gambia": "Africa",
    "Ghana": "Africa",
    "Guinea": "Africa",
    "Guinea-Bissau": "Africa",
    "Kenya": "Africa",
    "Lesotho": "Africa",
    "Liberia": "Africa",
    "Libya": "Africa",
    "Madagascar": "Africa",
    "Malawi": "Africa",
    "Mali": "Africa",
    "Mauritania": "Africa",
    "Mauritius": "Africa",
    "Mayotte": "Africa",
    "Morocco": "Africa",
    "Mozambique": "Africa",
    "Namibia": "Africa",
    "Niger": "Africa",
    "Nigeria": "Africa",
    "Reunion": "Africa",
    "Rwanda": "Africa",
    "Sao Tome and Principe": "Africa",
    "Senegal": "Africa",
    "Seychelles": "Africa",
    "Sierra Leone": "Africa",
    "Somalia": "Africa",
    "South Africa": "Africa",
    "South Sudan": "Africa",
    "Sudan": "Africa",
    "Swaziland": "Africa",
    "Tanzania": "Africa",
    "Togo": "Africa",
    "Tunisia": "Africa",
    "Uganda": "Africa",
    "Western Sahara": "Africa",
    "Zambia": "Africa",
    "Zimbabwe": "Africa",
    # Oceania e Pacifico
    "American Samoa": "Oceania",
    "Australia": "Oceania",
    "Christmas Island": "Oceania",
    "Cocos (Keeling) Islands": "Oceania",
    "Cook Islands": "Oceania",
    "Fiji": "Oceania",
    "French Polynesia": "Oceania",
    "Guam": "Oceania",
    "Kiribati": "Oceania",
    "Marshall Islands": "Oceania",
    "Micronesia": "Oceania",
    "Nauru": "Oceania",
    "New Caledonia": "Oceania",
    "New Zealand": "Oceania",
    "Niue": "Oceania",
    "Norfolk Island": "Oceania",
    "Northern Mariana Islands": "Oceania",
    "Palau": "Oceania",
    "Papua New Guinea": "Oceania",
    "Samoa": "Oceania",
    "Solomon Islands": "Oceania",
    "Tonga": "Oceania",
    "Tuvalu": "Oceania",
    "Vanuatu": "Oceania",
    "Wallis and Futuna": "Oceania",
}
