"""Canonical symptom vocabulary, aliases, and condition profiles.

This module is the single source of truth for:
  * which symptoms the model understands (SYMPTOMS)
  * how free-text user input maps to those symptoms (ALIASES)
  * the mock "medical knowledge" used to synthesise training data (CONDITION_PROFILES)

NOTE: The profiles are simplified and illustrative only. They are NOT clinically
validated and must not be used for real diagnosis.
"""

from __future__ import annotations

# Each condition has "core" symptoms (very likely present) and "occasional"
# symptoms (sometimes present). The data generator samples from these.
CONDITION_PROFILES: dict[str, dict[str, list[str]]] = {
    "Common Cold": {
        "core": ["runny nose", "sneezing", "sore throat", "nasal congestion"],
        "occasional": ["cough", "mild fever", "headache", "fatigue", "watery eyes"],
    },
    "Influenza (Flu)": {
        "core": ["high fever", "body aches", "fatigue", "chills", "cough"],
        "occasional": ["headache", "sore throat", "runny nose", "loss of appetite", "sweating"],
    },
    "COVID-19": {
        "core": ["fever", "dry cough", "fatigue", "loss of taste or smell"],
        "occasional": ["shortness of breath", "body aches", "sore throat", "headache", "diarrhea"],
    },
    "Seasonal Allergies": {
        "core": ["sneezing", "itchy eyes", "watery eyes", "runny nose"],
        "occasional": ["nasal congestion", "itchy throat", "cough", "fatigue"],
    },
    "Migraine": {
        "core": ["severe headache", "sensitivity to light", "nausea"],
        "occasional": ["sensitivity to sound", "blurred vision", "dizziness", "vomiting", "fatigue"],
    },
    "Food Poisoning": {
        "core": ["nausea", "vomiting", "diarrhea", "abdominal pain"],
        "occasional": ["mild fever", "chills", "loss of appetite", "fatigue", "headache"],
    },
    "Strep Throat": {
        "core": ["severe sore throat", "painful swallowing", "fever", "swollen lymph nodes"],
        "occasional": ["headache", "red spots on palate", "chills", "loss of appetite"],
    },
    "Urinary Tract Infection": {
        "core": ["burning urination", "frequent urination", "lower abdominal pain"],
        "occasional": ["cloudy urine", "mild fever", "back pain", "fatigue", "blood in urine"],
    },
    "Gastroesophageal Reflux (GERD)": {
        "core": ["heartburn", "chest discomfort", "acid regurgitation"],
        "occasional": ["difficulty swallowing", "chronic cough", "nausea", "sore throat"],
    },
    "Bronchitis": {
        "core": ["persistent cough", "mucus production", "chest discomfort", "fatigue"],
        "occasional": ["shortness of breath", "mild fever", "wheezing", "sore throat", "chills"],
    },
    "Sinusitis": {
        "core": ["facial pain", "nasal congestion", "thick nasal discharge", "headache"],
        "occasional": ["reduced sense of smell", "cough", "fatigue", "mild fever", "tooth pain"],
    },
    "Dehydration": {
        "core": ["thirst", "dry mouth", "dizziness", "dark urine"],
        "occasional": ["fatigue", "headache", "reduced urination", "confusion"],
    },
    "Anxiety / Panic Attack": {
        "core": ["rapid heartbeat", "shortness of breath", "sweating", "trembling"],
        "occasional": ["chest discomfort", "dizziness", "nausea", "feeling of dread", "numbness or tingling"],
    },
    "Iron-Deficiency Anemia": {
        "core": ["fatigue", "pale skin", "weakness", "shortness of breath"],
        "occasional": ["dizziness", "cold hands and feet", "brittle nails", "headache", "rapid heartbeat"],
    },
}

# Sorted, de-duplicated list of every symptom the model knows about.
SYMPTOMS: list[str] = sorted(
    {s for profile in CONDITION_PROFILES.values() for group in profile.values() for s in group}
)

CONDITIONS: list[str] = sorted(CONDITION_PROFILES)

# Common lay-terms mapped to canonical symptoms. Keys must be lower-case.
ALIASES: dict[str, str] = {
    "temperature": "fever",
    "feverish": "fever",
    "high temperature": "high fever",
    "runny nose": "runny nose",
    "stuffy nose": "nasal congestion",
    "blocked nose": "nasal congestion",
    "congestion": "nasal congestion",
    "throat pain": "sore throat",
    "scratchy throat": "itchy throat",
    "tired": "fatigue",
    "tiredness": "fatigue",
    "exhaustion": "fatigue",
    "muscle pain": "body aches",
    "muscle aches": "body aches",
    "aches": "body aches",
    "throwing up": "vomiting",
    "puking": "vomiting",
    "feeling sick": "nausea",
    "queasy": "nausea",
    "stomach ache": "abdominal pain",
    "stomach pain": "abdominal pain",
    "tummy ache": "abdominal pain",
    "loose stools": "diarrhea",
    "diarrhoea": "diarrhea",
    "migraine": "severe headache",
    "light sensitivity": "sensitivity to light",
    "dizzy": "dizziness",
    "lightheaded": "dizziness",
    "palpitations": "rapid heartbeat",
    "racing heart": "rapid heartbeat",
    "breathlessness": "shortness of breath",
    "short of breath": "shortness of breath",
    "can't smell": "loss of taste or smell",
    "cant taste": "loss of taste or smell",
    "loss of smell": "loss of taste or smell",
    "loss of taste": "loss of taste or smell",
    "acid reflux": "acid regurgitation",
    "peeing a lot": "frequent urination",
    "painful urination": "burning urination",
    "shaking": "trembling",
    "pale": "pale skin",
    "weak": "weakness",
    "thirsty": "thirst",
    "itchy eyes": "itchy eyes",
}


def normalize_symptom(raw: str) -> str | None:
    """Map a raw user string to a canonical symptom, or None if unrecognised."""
    key = " ".join(raw.strip().lower().split())
    if not key:
        return None
    if key in SYMPTOMS:
        return key
    return ALIASES.get(key)
