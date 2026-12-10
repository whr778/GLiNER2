"""Names for abbreviated labels in the dataset censuses.

A description is included only when the annotation scheme itself names the
abbreviation. Labels that are already the word (`DATE`, `person`) are left
out, except `thainer_v2_2`, whose training run asks for the corpus author's
gloss on every tag. The same code keeps the meaning it has in that dataset:
NER-UK `LOC` includes countries, and ACE `LOC` is the geographical place
beside `GPE`.
"""

from __future__ import annotations

# (description, source family). Shared entries apply in every dataset that
# uses the code. A dataset map below replaces them when the scheme differs.
_SHARED = {
    "PER": ("person", "conll"),
    "ORG": ("organization", "conll"),
    "LOC": ("location", "conll"),
    "MISC": ("miscellaneous", "conll"),
    "NUM": ("number", "conll"),
    "GPE": ("geo-political entity: a country, city, or other region defined by a political group", "ace"),
    "FAC": ("facility: a building or other permanent structure", "ace"),
    "VEH": ("vehicle", "ace"),
    "WEA": ("weapon", "ace"),
    "MHI": ("medical or health issue", "aida"),
    "SID": ("side", "aida"),
    "COM": ("commodity", "aida"),
    "CRM": ("crime", "aida"),
    "PII": ("personally identifiable information", "casie"),
    "CVE": ("Common Vulnerabilities and Exposures identifier", "casie"),
}

# ACE location, used only when the dataset also has GPE, so the two stay distinct.
_ACE_LOC = ("geographical place, such as a river, mountain, or area", "ace")

_SPECIFIC = {
    "ner_uk": {
        "PERS": ("person: a human, a character, or a named animal", "ner-uk"),
        "ORG": ("organization: a company, agency, institution, party, band, or named project", "ner-uk"),
        "LOC": ("location: a country, settlement, region, water, or named building", "ner-uk"),
        "MON": ("sum of money, including the currency", "ner-uk"),
        "PCT": ("percentage", "ner-uk"),
        "ART": ("artifact: a book, song, device, vehicle, or other made thing", "ner-uk"),
        "DOC": ("unique document, such as a contract, order, or bill", "ner-uk"),
        "QUANT": ("number with a unit of measure", "ner-uk"),
        "MISC": ("named entity of none of the other types", "ner-uk"),
    },
    "klue_ner": {
        "PS": ("person: the name of an individual or a group", "klue"),
        "LC": ("location: a district, province, or geographical place", "klue"),
        "OG": ("organization or enterprise", "klue"),
        "DT": ("date, period, era, or age", "klue"),
        "TI": ("time", "klue"),
        "QT": ("quantity or number, including a unit", "klue"),
    },
    "klue_re": {
        "DAT": ("date and time", "klue"),
        "POH": ("other proper noun", "klue"),
        "NOH": ("other numeral", "klue"),
    },
    "factrueval": {
        "LocOrg": ("location mentioned as an organization", "factru"),
    },
    "thainer_v2_2": {
        # Wannaphong Phatthiyaphaibun, Thai NER 2.2, Zenodo 10.5281/zenodo.10795907.
        # The card's Tag list is the wording. AGO is the age tag in that corpus
        # and is absent from the list. FACILITY is a tag in the ClassLabel
        # inventory and is also absent; the gloss is the tag.
        "AGO": ("age", "thai"),
        "DATE": ("date", "thai"),
        "EMAIL": ("email", "thai"),
        "FACILITY": ("facility", "thai"),
        "LAW": ("legislation", "thai"),
        "LEN": ("length", "thai"),
        "LOCATION": ("location", "thai"),
        "MONEY": ("the amount", "thai"),
        "ORGANIZATION": ("company or organization", "thai"),
        "PERCENT": ("percent", "thai"),
        "PERSON": ("person name", "thai"),
        "PHONE": ("phone number", "thai"),
        "TEMPERATURE": ("temperature", "thai"),
        "TIME": ("time", "thai"),
        "URL": ("URL", "thai"),
        "ZIP": ("zip code", "thai"),
    },
    "vietnamese_ecommerce_ner": {
        "COMPAT": ("compatibility, which device or product it fits", "vie"),
        "SPEC": ("technical specification", "vie"),
    },
    "phoner_covid19": {
        "PATIENT_ID": ("identifier of a COVID-19 patient in Vietnam", "phoner"),
    },
    "craft": {
        "CHEBI": ("chemical, from the Chemical Entities of Biological Interest ontology", "craft"),
        "CL": ("cell type, from the Cell Ontology", "craft"),
        "GGP": ("gene or gene product", "craft"),
        "GO": ("Gene Ontology concept", "craft"),
        "SO": ("Sequence Ontology concept", "craft"),
    },
    "bkee": {
        "SEN": ("sentence: a penalty or prison term", "ace"),
    },
}

# AIDA codes share their spelling with unrelated tags (NuNER uses CRM for a
# product). They are described only beside the ACE entity inventory.
_AIDA = {"MHI", "SID", "COM", "CRM"}
_AIDA_WITH = {"GPE", "FAC", "WEA"}

_DATASET_NOTE = {
    "ner_uk": "NER-UK annotation rules.",
    "klue_ner": "KLUE (Park et al., 2021).",
    "klue_re": "KLUE (Park et al., 2021).",
    "factrueval": "FactRuEval 2016.",
    "thainer_v2_2": "Thai NER 2.2 tag list (Wannaphong 2024). AGO is the age tag in that corpus. FACILITY is a tag there and has no separate sentence in the list.",
    "vietnamese_ecommerce_ner": "ViEcomNER label schema.",
    "phoner_covid19": "PhoNER_COVID19 annotation guidelines.",
    "craft": "CRAFT ontologies.",
    "bkee": "ACE 2005 entity guidelines, which BKEE's annotation follows. SEN is the ACE sentence value.",
    "wikievents": "ACE 2005 entity types, plus the AIDA types for a medical issue, a side, a commodity, and a crime.",
    "wikievents_off": "ACE 2005 entity types, plus the AIDA types for a medical issue, a side, a commodity, and a crime.",
    "casie": "CASIE entity types. GPE is a geo-political entity.",
    "casie_off": "CASIE entity types. GPE is a geo-political entity.",
    "casie_typed": "CASIE entity types. GPE is a geo-political entity.",
    "collection3": "CoNLL-style entity types.",
    "finer_ord": "CoNLL-style entity types.",
    "docred": "CoNLL-style entity types.",
    "redocred": "CoNLL-style entity types.",
}


def described(dataset: str, labels) -> tuple[list[tuple[str, str]], list[str]]:
    """Rows of (label, description) for abbreviations present in `labels`, and the source lines."""
    present = set(labels)
    spec = _SPECIFIC.get(dataset, {})
    rows = []
    families = set()
    for label in sorted(present, key=lambda s: (s.lower(), s)):
        if label in spec:
            text, family = spec[label]
        elif label == "LOC" and "GPE" in present:
            text, family = _ACE_LOC
        elif label in _AIDA and not (present & _AIDA_WITH):
            continue
        elif label in _SHARED:
            text, family = _SHARED[label]
            # Person and organization keep the ACE note when the dataset uses GPE.
            if label in ("PER", "ORG") and "GPE" in present:
                family = "ace"
        else:
            continue
        rows.append((label, text))
        families.add(family)
    notes = []
    if dataset in _DATASET_NOTE:
        notes.append(_DATASET_NOTE[dataset])
    elif "ace" in families and present & {"FAC", "VEH", "WEA"}:
        notes.append("ACE 2005 names the entity types. AIDA names MHI, SID, COM, and CRM when this dataset uses them.")
    elif "conll" in families and "ace" not in families:
        notes.append("CoNLL-style names for these tags.")
    return rows, notes
