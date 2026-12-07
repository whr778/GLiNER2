"""Map pile phrase labels onto v4 entity labels.

A phrase is kept only when its head names an entity type in
``unified-full-v4.yaml``. A phrase that is not an entity is omitted.
``Miscellaneous`` is not a reject bin.

The head is the last noun of the span before a preposition, relativizer,
or participle (``player`` in ``former football player``, ``cost`` in
``cost of acquiring a player``). An appositive introduced by ``, a|an|the``
supplies the head instead. Whole-phrase values (``$62,700,000``, an email,
a date) are matched before the head.

    uv run python tools/train/map_pile_phrases.py --trace
    uv run python tools/train/map_pile_phrases.py --write
"""
from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PHRASES = ROOT / "tools/train/config/labels/pile_ner_phrase_labels.txt"
V4 = ROOT / "tools/train/config/labels/unified-full-v4.yaml"
OUT = ROOT / "tools/train/config/labels/pile_phrase_to_entity.py"

# The head is the last word before one of these.
_CUT = {
    "of", "for", "in", "on", "at", "by", "with", "from", "after", "during", "into",
    "about", "between", "within", "without", "through", "over", "under", "via",
    "inside", "outside", "onto", "upon", "across", "among", "amongst", "against",
    "toward", "towards", "around", "before", "behind", "below", "above", "near",
    "along", "per", "versus", "vs", "than", "using", "despite", "except", "unlike",
    "that", "which", "who", "whom", "whose", "where", "when", "while", "to",
    "used", "designed", "intended", "able", "called", "named", "known", "based",
    "related", "associated", "caused", "located", "published", "owned", "operated",
    "built", "created", "developed", "written", "played", "starring", "featuring",
    "held", "given", "received", "involved", "consisting", "comprising", "covering",
    "following", "according", "serving", "working", "making", "providing",
    "containing", "including", "representing", "born", "directed", "founded",
    "established", "formed", "led", "offered", "provided", "required", "needed",
    "seen", "found", "described", "defined", "measured", "performed", "conducted",
    "produced", "generated", "stored", "encoded", "expressed", "responsible",
    "available", "capable", "derived", "obtained", "extracted", "isolated",
    "identified", "considered", "regarded", "referred", "comprising", "holding",
    "having", "being", "wearing", "carrying", "running", "living", "dying",
    "killed", "shot", "elected", "appointed", "trained", "specializing",
    "specialised", "specialized", "focused", "focusing", "aimed", "meant",
    "supposed", "trying", "seeking", "wanting", "needing", "allowing", "letting",
    "helping", "preventing", "detecting", "removing", "treating", "causing",
    "affecting", "involving", "regarding", "concerning", "supporting", "opposing",
    "representing", "managing", "operating", "controlling", "regulating",
    "governing", "leading", "commanding", "fighting", "winning", "losing",
    "scoring", "playing", "singing", "writing", "painting", "drawing", "filming",
    "directing", "producing", "publishing", "editing", "selling", "buying",
    "trading", "investing", "funding", "financing", "owning", "leasing",
    "renting", "building", "constructing", "manufacturing", "assembling",
    "installing", "deploying", "implementing", "executing", "compiling",
    "parsing", "rendering", "displaying", "showing", "listing", "returning",
    "accepting", "receiving", "sending", "transmitting", "storing", "loading",
    "saving", "reading", "opening", "closing", "starting", "stopping",
    "launching", "hosted", "hosting", "powered", "driven", "inspired",
    "influenced", "compared", "relative", "equivalent", "equal", "identical",
    "similar", "different", "other", "another", "such",
}

_DETS = {"a", "an", "the"}
_TOKEN = re.compile(r"[A-Za-z0-9$%°]+(?:[./'+-][A-Za-z0-9$%°]+)*")
_NUM_TAIL = re.compile(r"^(?:v|ver)?\d+(?:\.\d+){0,4}[a-z]?$", re.I)
_APPOSITIVE = re.compile(r",\s+(a|an|the)\b", re.I)

_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_DATE = re.compile(
    rf"^(?:{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}\.?,?\s+\d{{4}}"
    rf"|\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{2,4}})$",
    re.I,
)
_YEAR = re.compile(r"^(?:1[0-9]{3}|20[0-9]{2})$")
_MONEY = re.compile(
    r"^(?:(?:usd|eur|gbp|us\$)\s*)?[$€£]\s*\d[\d,]*(?:\.\d+)?"
    r"(?:\s*(?:million|billion|thousand|m|bn))?$"
    r"|^\d[\d,]*(?:\.\d+)?(?:\s*(?:million|billion|thousand))?\s*"
    r"(?:dollars|usd|euros|eur|pounds|gbp)$",
    re.I,
)
_PERCENT = re.compile(r"^\d[\d,]*(?:\.\d+)?\s*(?:%|percent)$", re.I)
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_URL = re.compile(r"^(?:https?://|www\.)\S+$", re.I)
_IP = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
_CVE = re.compile(r"^CVE-\d{4}-\d{4,}$", re.I)
_FILE = re.compile(
    r"^(?:/[\w./-]+|[\w.-]+\.(?:py|js|java|xml|json|txt|pdf|dll|exe|cs|rb|go|rs|"
    r"html|css|yml|yaml|md|csv|tsv|c|h|cpp|hpp))$",
    re.I,
)
_DISTANCE = re.compile(
    r"^-?\d[\d,]*(?:\.\d+)?\s*(?:km|m|cm|mm|mi|miles|ft|feet|in|inches|yd|yards)$",
    re.I,
)
_MEASURE = re.compile(
    r"^-?\d[\d,]*(?:\.\d+)?\s*(?:kg|g|mg|lb|lbs|oz|l|ml|hz|khz|mhz|ghz|kb|mb|gb|tb|"
    r"px|°c|°f|celsius|fahrenheit)$",
    re.I,
)

# Last two words of the head span. None means the phrase is not an entity.
_BIGRAM = {
    ("operating", "system"): "Operating_System",
    ("file", "system"): "Software",
    ("programming", "language"): "Programming_Language",
    ("markup", "language"): "Programming_Language",
    ("software", "library"): "Software_Library",
    ("security", "vulnerability"): "Security_Vulnerability",
    ("political", "party"): "Political_Party",
    ("video", "game"): "Software",
    ("computer", "game"): "Software",
    ("cell", "type"): "Cell_Type",
    ("cell", "line"): "Cell_Type",
    ("department", "store"): "Facility",
    ("search", "engine"): "Software",
    ("game", "engine"): "Software",
    ("nervous", "system"): "Body_Part",
    ("immune", "system"): "Body_Part",
    ("digestive", "system"): "Body_Part",
    ("respiratory", "system"): "Body_Part",
    ("cardiovascular", "system"): "Body_Part",
    ("skeletal", "system"): "Body_Part",
    ("muscular", "system"): "Body_Part",
    ("lymphatic", "system"): "Body_Part",
    ("endocrine", "system"): "Body_Part",
    ("reproductive", "system"): "Body_Part",
    ("urinary", "system"): "Body_Part",
    ("gene", "product"): "Protein",
    ("gene", "expression"): None,
    ("school", "thought"): None,
    ("man", "page"): None,
}

_PERSON = {
    "person", "people", "player", "politician", "president", "actor", "actress",
    "singer", "vocalist", "priest", "explorer", "footballer", "judge", "artist",
    "author", "scientist", "researcher", "soldier", "officer", "king", "queen",
    "emperor", "poet", "writer", "composer", "musician", "athlete", "coach",
    "director", "professor", "doctor", "nurse", "lawyer", "engineer", "journalist",
    "activist", "saint", "philosopher", "mathematician", "physicist", "chemist",
    "historian", "painter", "sculptor", "architect", "inventor", "scholar",
    "student", "teacher", "bishop", "pope", "warrior", "knight", "general",
    "admiral", "commander", "detective", "pilot", "astronaut", "minister",
    "senator", "governor", "mayor", "founder", "patient", "resident", "citizen",
    "novelist", "playwright", "screenwriter", "rapper", "dancer", "photographer",
    "chef", "surgeon", "physician", "psychiatrist", "psychologist", "economist",
    "diplomat", "ambassador", "chancellor", "pharaoh", "infant", "child", "boy",
    "girl", "woman", "gentleman", "lady", "widow", "widower", "orphan", "refugee",
    "immigrant", "veteran", "celebrity", "monarch", "prince", "princess", "duke",
    "duchess", "earl", "baron", "pirate", "prisoner", "inmate", "defendant",
    "plaintiff", "witness", "victim", "suspect", "criminal", "gymnast", "swimmer",
    "runner", "cyclist", "boxer", "wrestler", "golfer", "pitcher", "quarterback",
    "goalkeeper", "goalie", "midfielder", "defender", "striker", "cricketer",
    "bowler", "batsman", "umpire", "referee", "commentator", "presenter", "editor",
    "reporter", "correspondent", "columnist", "blogger", "designer", "developer",
    "programmer", "analyst", "consultant", "manager", "executive", "entrepreneur",
    "investor", "banker", "trader", "broker", "accountant", "auditor", "cashier",
    "clerk", "secretary", "employee", "worker", "farmer", "sailor", "cadet",
    "spokesperson", "spokesman", "spokeswoman", "leader", "ruler", "dictator",
    "premier", "headmaster", "principal", "dean", "lecturer", "instructor",
    "tutor", "pupil", "graduate", "alumnus", "alumna", "fellow", "cardiologist",
    "neurologist", "oncologist", "pediatrician", "paediatrician", "dentist",
    "pharmacist", "therapist", "midwife", "paramedic", "clinician", "pathologist",
    "radiologist", "caregiver", "husband", "wife", "mother", "father", "parent",
    "son", "daughter", "brother", "sister", "sibling", "uncle", "aunt", "cousin",
    "nephew", "niece", "grandmother", "grandfather", "grandparent", "ancestor",
    "descendant", "heir", "baby", "toddler", "teenager", "adolescent", "adult",
    "elder", "spouse", "dietitian", "dietician", "songwriter", "guitarist",
    "drummer", "bassist", "pianist", "violinist", "conductor", "choreographer",
    "filmmaker", "producer", "animator", "illustrator", "cartoonist", "essayist",
    "biographer", "archaeologist", "anthropologist", "sociologist", "linguist",
    "geologist", "biologist", "botanist", "zoologist", "astronomer", "economist",
    "statistician", "epidemiologist", "geneticist", "biochemist", "neuroscientist",
    "veterinarian", "plumber", "electrician", "mechanic", "carpenter", "tailor",
    "baker", "barber", "librarian", "curator", "translator", "interpreter",
    "captain", "lieutenant", "colonel", "sergeant", "sheriff", "prosecutor",
    "attorney", "solicitor", "barrister", "magistrate", "legislator", "congressman",
    "congresswoman", "representative", "councillor", "councilor", "commissioner",
    "inspector", "volunteer", "candidate", "nominee", "individual", "individuals",
    "user", "member", "character", "man", "founder", "cofounder", "filmmaker",
    "actor", "singer", "player", "dietitian", "footballer", "goalkeeper",
    "pediatrician", "surgeon", "physician", "nurse", "scientist", "researcher",
    "professor", "student", "teacher", "doctor", "patient", "author", "artist",
    "poet", "writer", "journalist", "politician", "president", "minister",
    "senator", "governor", "mayor", "judge", "lawyer", "attorney", "priest",
    "bishop", "pope", "king", "queen", "prince", "princess", "emperor", "explorer",
    "soldier", "officer", "pilot", "astronaut", "athlete", "coach", "director",
}

_ORG = {
    "company", "organization", "organisation", "corporation", "institute",
    "institution", "foundation", "association", "federation", "subsidiary",
    "startup", "firm", "conglomerate", "nonprofit", "ngo", "ministry", "airline",
    "publisher", "committee", "commission", "council", "bureau", "authority",
    "university", "college", "academy",
}

_SPORT = re.compile(
    r"\b(football|soccer|basketball|baseball|hockey|cricket|rugby|tennis|"
    r"volleyball|nfl|nba|mlb|nhl|fifa|olympic|olympics|ncaa|bundesliga|"
    r"premier league|la liga|serie a|mls|wnba|fc|afc|nfc)\b",
    re.I,
)
_POLITICAL = re.compile(
    r"\b(political|republican|democratic|democrat|labour|labor|communist|"
    r"socialist|nationalist|conservative|parliamentary|election)\b",
    re.I,
)
_CODE_CUE = re.compile(
    r"\b(struct|class|array|enum|union|field|parameter|variable|object)\b",
    re.I,
)
_FICTION = re.compile(
    r"\b(film|movie|novel|play|story|series|episode|actor|played|game|tv|"
    r"television|anime|manga|book|character)\b",
    re.I,
)
_BIO_CELL = re.compile(
    r"\b(protein|membrane|nucleus|dna|rna|tissue|organism|stem|apoptosis|"
    r"mitochondri\w*|cytoplasm|chromosome|cellular|neuron|bacteria|virus|"
    r"tumor|tumour|cancer|immune|blood|muscle|epithelial)\b",
    re.I,
)
_CELL_VETO = re.compile(
    r"\b(spreadsheet|electrolytic|battery|prison|jail|photovoltaic|fuel cell|"
    r"solar cell|table cell|grid cell)\b",
    re.I,
)
_SPECIES_VETO = re.compile(r"\b(oxygen|reactive|chemical|ionic|radical|ros)\b", re.I)
_COMPOUND_CUE = re.compile(
    r"\b(chemical|molecular|organic|synthetic|inorganic|intermetallic|molecule|acid|salt)\b",
    re.I,
)
_SOFT_LIB = re.compile(
    r"\b(software|python|java|javascript|library|dll|package|crate|gem|module|"
    r"shared library|header|api|sdk|framework|compiler)\b",
    re.I,
)
_PUBLIC_LIB = re.compile(r"\b(public|lending|municipal|branch|carnegie|books)\b", re.I)
_PROG_LANG = re.compile(
    r"\b(programming|python|java|javascript|typescript|sql|markup|compiler|"
    r"syntax|scripting|html|css|ruby|rust|golang|php|perl|scala|kotlin|"
    r"swift|haskell|erlang|elixir|clojure|lisp|fortran|cobol|bash|shell)\b",
    re.I,
)
_SOFT_PROG = re.compile(
    r"\b(software|computer|application|programming|compiler|runtime|script|"
    r"executable|binary|daemon|server)\b",
    re.I,
)
_SOFT_VER = re.compile(
    r"\b(software|framework|\.net|dotnet|windows|linux|macos|ios|android|python|java|"
    r"javascript|php|ruby|ubuntu|debian|fedora|netbeans|maven|visual studio|"
    r"compiler|runtime|kernel|browser|library|app|application|program|ide|"
    r"sdk|jdk|api|firmware|game|os)\b",
    re.I,
)
_VER_VETO = re.compile(
    r"\b(book|novel|poem|gene|protein|vitamin|manuscript|translation|edition)\b",
    re.I,
)
_FRAMEWORK_SOFT = re.compile(
    r"\b(software|application|python|java|javascript|php|web|api|library|testing|"
    r"open-source|open source|\.net|dotnet|windows|linux|django|spring|rails|"
    r"angular|react|flask|sdk|compiler|runtime|app)\b",
    re.I,
)
_FILM_VETO = re.compile(
    r"\b(polymer|oxide|coating|plastic|conductive|thin-film|thin film|"
    r"photographic|liquid|metal|graphene|nanoparticle)\b",
    re.I,
)
_MED = re.compile(
    r"\b(medical|clinical|patient|disease|surgical|surgery|dental|therapy|"
    r"therapeutic|hospital|physician|drug|diagnosis|diagnostic)\b",
    re.I,
)
_PLANT_FACILITY = re.compile(
    r"\b(power|sewage|treatment|manufacturing|nuclear|coal|industrial|"
    r"chemical|gas|steel|cement|desalination|wastewater)\b",
    re.I,
)
_PLANT_ORG = re.compile(
    r"\b(species|flower|leaf|seed|genus|tree|crop|botanical|plant|root|stem|"
    r"photosynthes|cultivar|shrub|herb|moss|fern|algae)\b",
    re.I,
)
_BANK_VETO = re.compile(
    r"\b(memory|data|blood|gene|cell|tissue|sperm|seed|river|west bank|"
    r"food bank|piggy|image|note|soil|eye)\b",
    re.I,
)
_PLAYER_VETO = re.compile(
    r"\b(media player|music player|mp3 player|audio player|cassette player|"
    r"record player|cd player|dvd player|video player)\b",
    re.I,
)
_KING_VETO = re.compile(r"\b(salmon|crab|cobra|penguin|snake|prawn)\b", re.I)
_QUEEN_VETO = re.compile(r"\b(bee|conch|ant)\b", re.I)
_GOV = re.compile(
    r"\b(government|federal|regulatory|intelligence|national|ministry|municipal)\b",
    re.I,
)
_MATERIAL_FILM = _FILM_VETO


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text)


def _span(phrase: str) -> list[str]:
    """Words of the head noun phrase."""
    match = _APPOSITIVE.search(phrase)
    text = phrase[match.start() + 1:] if match else phrase
    words = _tokens(text)
    if words and words[0].lower() in _DETS:
        words = words[1:]
    for i, word in enumerate(words):
        if i and word.lower() in _CUT:
            words = words[:i]
            break
    while words and _NUM_TAIL.match(words[-1]):
        words.pop()
    if words and words[0].lower() in _DETS:
        words = words[1:]
    return words


def _singular(word: str) -> list[str]:
    w = word.lower().strip("'")
    if w.endswith("'s"):
        w = w[:-2]
    found = [w]
    if len(w) > 4 and w.endswith("ies"):
        found.append(w[:-3] + "y")
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        found.append(w[:-1])
    if "-" in word:
        found.append(word.lower().rsplit("-", 1)[-1])
    return found


def _hit(word: str, table: set[str]) -> str | None:
    for cand in _singular(word):
        if cand in table:
            return cand
    return None


_KNOWN = _ORG | {
    "school", "team", "party", "agency", "hospital", "clinic", "museum", "airport",
    "stadium", "arena", "theater", "theatre", "prison", "jail", "hotel", "restaurant",
    "cathedral", "chapel", "mosque", "synagogue", "temple", "warehouse", "factory",
    "campus", "observatory", "building", "library", "city", "town", "village",
    "capital", "country", "river", "mountain", "lake", "ocean", "sea", "island",
    "continent", "desert", "forest", "valley", "peninsula", "bay", "gulf", "canal",
    "county", "province", "republic", "kingdom", "nation", "empire", "disease",
    "illness", "cancer", "carcinoma", "leukemia", "leukaemia", "lymphoma", "melanoma",
    "diabetes", "influenza", "tuberculosis", "malaria", "syndrome", "disorder",
    "symptom", "drug", "medication", "medicine", "vaccine", "antibiotic",
    "pharmaceutical", "gene", "protein", "enzyme", "antibody", "antigen", "chemical",
    "compound", "element", "cell", "tissue", "organ", "virus", "bacteria", "bacterium",
    "fungus", "fungi", "organism", "insect", "bird", "fish", "mammal", "animal",
    "species", "plant", "software", "application", "app", "firmware", "compiler",
    "browser", "kernel", "framework", "algorithm", "database", "language", "version",
    "program", "protocol", "vulnerability", "extension", "film", "movie", "documentary",
    "song", "ballad", "anthem", "book", "novel", "poem", "memoir", "textbook", "album",
    "magazine", "journal", "newspaper", "periodical", "weapon", "gun", "rifle",
    "pistol", "missile", "bomb", "sword", "vehicle", "car", "truck", "aircraft",
    "airplane", "aeroplane", "helicopter", "ship", "boat", "submarine", "bicycle",
    "motorcycle", "locomotive", "train", "law", "statute", "treaty", "constitution",
    "award", "medal", "trophy", "prize", "product", "festival", "conference", "battle",
    "war", "election", "ceremony", "tournament", "championship", "concert", "treatment",
    "procedure", "bank", "code",
}


def _canon(raw: str) -> str | None:
    for cand in _singular(raw):
        if cand in _KNOWN:
            return cand
    return None


def classify(phrase: str) -> str | None:
    """Return the v4 entity label for ``phrase``, or None when it is not that entity."""
    text = phrase.strip()
    if not text or " " not in text and len(text) <= 1:
        return None
    low = text.lower()
    if _EMAIL.match(text):
        return "Email_Address"
    if _URL.match(text):
        return "Url"
    if _IP.match(text):
        return "Ip_Address"
    if _MONEY.match(text):
        return "Money"
    if _PERCENT.match(text):
        return "Percent"
    if _DATE.match(text) or _YEAR.match(text):
        return "Date"
    if _CVE.match(text):
        return "Identifier"
    if _FILE.match(text):
        return "File_Name"
    if _DISTANCE.match(text):
        return "Distance"
    if _MEASURE.match(text):
        return "Measurement"
    words = _span(text)
    if len(words) >= 2:
        prev = words[-2].lower()
        for cand in _singular(words[-1]):
            if (prev, cand) in _BIGRAM:
                return _BIGRAM[(prev, cand)]
    return _from_head(text, low, words)


def _from_head(text: str, low: str, words: list[str]) -> str | None:
    if not words:
        return None
    person = _hit(words[-1], _PERSON)
    if person:
        return _person(low, person)
    head = _canon(words[-1])
    if head is None:
        return None
    if head == "ministry":
        return "Government_Agency"
    if head in {"university", "college", "academy", "school"}:
        if head == "school" and re.search(r"\bschool of (thought|fish)\b", low):
            return None
        return "Educational_Institution"
    if head == "company" and re.search(r"\bin the company of\b", low):
        return None
    if head in _ORG:
        return "Organization"
    if head == "team":
        return "Sports_Team" if _SPORT.search(low) else "Organization"
    if head == "party":
        if re.search(r"\b(wedding|birthday|surprise|dinner|sleepover|cocktail|third) party\b", low):
            return None
        if _POLITICAL.search(low) or text.endswith("Party") or "Party" in text:
            return "Political_Party"
        return None
    if head == "agency":
        return "Government_Agency" if _GOV.search(low) else "Organization"
    if head in {"hospital", "clinic", "museum", "airport", "stadium", "arena",
                "theater", "theatre", "prison", "jail", "hotel", "restaurant",
                "cathedral", "chapel", "mosque", "synagogue", "temple", "warehouse",
                "factory", "campus", "observatory"}:
        return "Facility"
    if head == "building":
        return "Building"
    if head == "library":
        if _SOFT_LIB.search(low):
            return "Software_Library"
        if _PUBLIC_LIB.search(low):
            return "Facility"
        return None
    if head in {"city", "town", "village", "capital"}:
        if head == "capital" and re.search(r"\b(venture|financial|working|share|human) capital\b", low):
            return None
        return "City" if head != "capital" else "City"
    if head == "country":
        return "Country"
    if head in {"river", "mountain", "lake", "ocean", "sea", "island", "continent",
                "desert", "forest", "valley", "peninsula", "bay", "gulf", "canal"}:
        return "Location"
    if head in {"county", "province", "republic", "kingdom", "nation", "empire"}:
        return "Geopolitical_Entity"
    if head in {"disease", "illness", "cancer", "carcinoma", "leukemia", "leukaemia",
                "lymphoma", "melanoma", "diabetes", "influenza", "tuberculosis", "malaria"}:
        return "Disease"
    if head == "syndrome":
        return "Disease"
    if head == "disorder":
        return "Disorder"
    if head == "symptom":
        return "Symptom"
    if head in {"drug", "medication", "medicine", "vaccine", "antibiotic", "pharmaceutical"}:
        return "Drug"
    if head == "gene":
        return "Gene"
    if head in {"protein", "enzyme", "antibody", "antigen"}:
        return "Protein"
    if head == "chemical":
        return "Chemical"
    if head == "compound":
        if re.search(r"\b(sentence|interest|joint|noun|eye|fracture|word)\b", low):
            return None
        return "Chemical_Compound" if _COMPOUND_CUE.search(low) else None
    if head == "element":
        if re.search(r"\b(finite|html|xml|array|interface)\b", low):
            return None
        if re.search(r"\b(chemical|periodic|atomic|isotope|halogen|noble gas)\b", low):
            return "Chemical_Element"
        return None
    if head in {"cell", "cells"}:
        if _CELL_VETO.search(low) or not _BIO_CELL.search(low):
            return None
        return "Cell"
    if head == "tissue":
        return "Tissue" if not re.search(r"\b(toilet|facial|kleenex|paper) tissue\b", low) else None
    if head == "organ":
        if re.search(r"\b(pipe organ|hammond|organist|organ builder|musical)\b", low):
            return None
        if re.search(r"\b(transplant|liver|heart|kidney|lung|brain|body|internal|donor)\b", low):
            return "Body_Part"
        return None
    if head in {"virus", "bacteria", "bacterium", "fungus", "fungi", "organism", "insect",
                "bird", "fish", "mammal", "animal"}:
        return "Organism"
    if head == "species":
        return None if _SPECIES_VETO.search(low) else "Species"
    if head == "plant":
        if _PLANT_FACILITY.search(low):
            return "Facility"
        if _PLANT_ORG.search(low):
            return "Organism"
        return None
    if head in {"software", "application", "app", "firmware", "compiler", "browser", "kernel"}:
        return "Software"
    if head == "framework":
        return "Framework" if _FRAMEWORK_SOFT.search(low) else None
    if head == "algorithm":
        return "Algorithm"
    if head == "database":
        return "Database"
    if head == "language":
        return "Programming_Language" if _PROG_LANG.search(low) else "Language"
    if head == "version":
        if _VER_VETO.search(low) or not _SOFT_VER.search(low):
            return None
        return "Software_Version"
    if head == "program":
        return "Software" if _SOFT_PROG.search(low) else None
    if head == "protocol":
        if re.search(r"\b(clinical|medical|experimental|treatment|study|trial)\b", low):
            return "Medical_Procedure" if _MED.search(low) else None
        return "Protocol"
    if head == "vulnerability":
        return "Security_Vulnerability" if re.search(r"\b(security|cve|software|web|network|xss|rce)\b", low) else None
    if head == "extension":
        if re.search(r"\bfile extension\b", low):
            return None
        return "Software_Extension" if _SOFT_LIB.search(low) or re.search(r"\b(browser|firefox|chrome|ide|plugin|add-on|addon)\b", low) else None
    if head in {"film", "movie", "documentary"}:
        return None if _MATERIAL_FILM.search(low) else "Film"
    if head in {"song", "ballad", "anthem"}:
        return "Song"
    if head in {"book", "novel", "poem", "memoir", "textbook"}:
        return "Book"
    if head in {"album", "ep"}:
        return "Work_Of_Art"
    if head in {"magazine", "journal", "newspaper", "periodical"}:
        return "Publication"
    if head in {"weapon", "gun", "rifle", "pistol", "missile", "bomb", "sword"}:
        return "Weapon"
    if head in {"vehicle", "car", "truck", "aircraft", "airplane", "aeroplane",
                "helicopter", "ship", "boat", "submarine", "bicycle", "motorcycle",
                "locomotive"}:
        return "Vehicle"
    if head == "train":
        return None if re.search(r"\b(train (a|the|an)|training)\b", low) else "Vehicle"
    if head in {"law", "statute", "treaty", "constitution"}:
        return "Law"
    if head in {"award", "medal", "trophy"}:
        return "Award"
    if head == "prize":
        return None if re.search(r"\b(cash|money|nobel|pulitzer|booker)\b", low) else "Award"
    if head == "product":
        if re.search(r"\b(gene|oncogene|protein) product\b", low):
            return "Protein"
        return "Product"
    if head == "conference":
        if re.search(r"\bathletic conference\b", low) or re.search(r"\b(collegiate|ncaa)\b.*\bconference\b", low):
            return "Organization"
        return "Event"
    if head in {"festival", "battle", "war", "election", "ceremony", "tournament",
                "championship", "concert"}:
        return "Event"
    if head == "treatment":
        return "Medical_Procedure" if _MED.search(low) or head == "treatment" and re.search(r"\b(medical|patient|clinical|drug|disease|cancer|therapy)\b", low) else None
    if head == "procedure":
        return "Medical_Procedure" if _MED.search(low) else None
    if head == "bank":
        if re.search(r"\bwest bank\b", low):
            return "Location"
        if re.search(r"\bfood bank\b", low):
            return "Organization"
        if _BANK_VETO.search(low):
            return None
        return "Organization"
    if head == "code":
        if re.search(r"\b(penal|criminal|civil|legal|statutory|code of law)\b", low):
            return "Law"
        if re.search(r"\b(source code|python|java|javascript|software|programming|html|css|php)\b", low):
            return "Software_Code"
        return None
    return None


def _person(low: str, head: str) -> str | None:
    if head == "member" and _CODE_CUE.search(low):
        return None
    if head == "character" and not _FICTION.search(low):
        return None
    if head == "user" and re.search(r"\b(username|user-defined|user id|user_id|user agent)\b", low):
        return None
    if head == "player" and _PLAYER_VETO.search(low):
        return None
    if head == "man" and re.search(r"\bman page\b", low):
        return None
    if head == "king" and _KING_VETO.search(low):
        return None
    if head == "queen" and _QUEEN_VETO.search(low):
        return None
    if head == "general" and re.search(r"\bin general\b", low):
        return None
    if head in {"child", "parent"} and re.search(
            r"\b(process|node|element|thread|span|class|company)\b", low):
        return None
    if head == "conductor" and re.search(
            r"\b(electrical|thermal|semiconductor|metal|lightning|superconductor)\b", low):
        return None
    if head == "fellow" and re.search(r"\bfellow (citizen|man|feeling)\b", low):
        return "Person"
    if re.search(r"\bin the company of\b", low):
        return None
    return "Person"


def entity_labels() -> set[str]:
    doc = yaml.safe_load(V4.read_text(encoding="utf-8"))
    return {v for v in doc["labels"]["entities"]["map"].values() if v}


def labels_emitted() -> set[str]:
    """Every label ``classify`` can return. Checked against v4 before a map is written."""
    fixed = {
        "Email_Address", "Url", "Ip_Address", "Money", "Percent", "Date", "Identifier",
        "File_Name", "Distance", "Measurement", "Operating_System", "Software",
        "Programming_Language", "Software_Library", "Security_Vulnerability",
        "Political_Party", "Cell_Type", "Facility", "Body_Part", "Person",
        "Organization", "Educational_Institution", "Sports_Team", "Government_Agency",
        "Building", "City", "Country", "Location", "Geopolitical_Entity", "Disease",
        "Disorder", "Symptom", "Drug", "Gene", "Protein", "Chemical", "Chemical_Compound",
        "Chemical_Element", "Cell", "Tissue", "Organism", "Species", "Framework",
        "Algorithm", "Database", "Language", "Software_Version", "Protocol",
        "Medical_Procedure", "Software_Extension", "Film", "Song", "Book", "Work_Of_Art",
        "Publication", "Weapon", "Vehicle", "Law", "Award", "Product", "Event",
        "Software_Code",
    }
    return fixed | {v for v in _BIGRAM.values() if v}


def iter_phrases():
    with PHRASES.open(encoding="utf-8") as handle:
        for line in handle:
            yield line.rstrip("\n")


def build() -> dict[str, str]:
    missing = labels_emitted() - entity_labels()
    if missing:
        raise SystemExit(f"labels not in {V4.name} entities: {sorted(missing)}")
    out = {}
    for phrase in iter_phrases():
        label = classify(phrase)
        if label:
            out[phrase] = label
    return out


def write_map(mapping: dict[str, str], path: Path = OUT) -> None:
    lines = [
        '"""Phrase to v4 entity label.',
        "",
        "Generated by tools/train/map_pile_phrases.py. A phrase that is not an",
        "entity is absent. Values are canonical entity labels in",
        "unified-full-v4.yaml.",
        '"""',
        "PHRASE_TO_ENTITY = {",
    ]
    for phrase, label in mapping.items():
        lines.append(f"    {phrase!r}: {label!r},")
    lines.append("}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def trace(mapping: dict[str, str], n: int = 8) -> None:
    from collections import Counter
    counts = Counter(mapping.values())
    total = sum(1 for _ in iter_phrases())
    print(f"mapped {len(mapping)} / {total}")
    for label, count in counts.most_common():
        print(f"{count:7d} {label}")
    rng = random.Random(0)
    by = {}
    for phrase, label in mapping.items():
        by.setdefault(label, []).append(phrase)
    for label, _ in counts.most_common():
        print(f"\n== {label} ==")
        pool = by[label]
        for phrase in rng.sample(pool, min(n, len(pool))):
            print(f"  {phrase[:180]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--examples", type=int, default=8)
    args = ap.parse_args()
    mapping = build()
    if args.trace:
        trace(mapping, args.examples)
    if args.write:
        write_map(mapping)
        print(f"wrote {OUT} ({len(mapping)} entries)")
    if not args.trace and not args.write:
        ap.error("pass --trace or --write")


if __name__ == "__main__":
    main()
