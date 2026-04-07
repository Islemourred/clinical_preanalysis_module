from typing import List, Dict
from loguru import logger

# Gender-specific conditions that should NEVER appear in the opposite gender
FEMALE_ONLY_CONDITIONS = [
    "ovarian cyst", "ovarian cancer", "endometriosis", "cervical cancer",
    "uterine fibroid", "ectopic pregnancy", "preeclampsia", "eclampsia",
    "polycystic ovary syndrome", "pcos", "turner syndrome",
]

MALE_ONLY_CONDITIONS = [
    "prostate cancer", "prostate hyperplasia", "testicular cancer",
    "testicular torsion", "erectile dysfunction", "klinefelter syndrome",
]

# Age-impossible conditions
ADULT_ONLY_CONDITIONS = [
    "alzheimer", "dementia", "osteoporosis", "menopause",
    "prostate hyperplasia", "erectile dysfunction",
]

PEDIATRIC_ONLY_CONDITIONS = [
    "kawasaki disease", "croup", "neonatal jaundice",
]


def check_demographic_rules(patient: Dict, entities: List[Dict]) -> List[Dict]:
    """
    Phase 4.1: Demographic Inconsistency Detection.
    
    Flags contradictions between patient demographics and extracted entities.
    Example: Male patient with "ovarian cyst" diagnosis.
    
    Args:
        patient: Dict with 'gender', 'age' keys.
        entities: Normalized entity list.
        
    Returns:
        List of ValidationFlag dicts.
    """
    flags = []
    gender = patient.get("gender", "U").upper()
    age = patient.get("age", 0)

    for ent in entities:
        text_lower = ent.get("text", "").lower()

        # Gender contradiction check
        if gender == "M":
            for condition in FEMALE_ONLY_CONDITIONS:
                if condition in text_lower:
                    flags.append({
                        "flag_type": "DEMOGRAPHIC",
                        "description": f"Gender contradiction: '{ent['text']}' is a female-specific condition but patient is Male.",
                        "severity": "CRITICAL",
                        "entity": ent["text"],
                        "rule": "GENDER_MISMATCH"
                    })
                    
        elif gender == "F":
            for condition in MALE_ONLY_CONDITIONS:
                if condition in text_lower:
                    flags.append({
                        "flag_type": "DEMOGRAPHIC",
                        "description": f"Gender contradiction: '{ent['text']}' is a male-specific condition but patient is Female.",
                        "severity": "CRITICAL",
                        "entity": ent["text"],
                        "rule": "GENDER_MISMATCH"
                    })

        # Age contradiction check
        if age < 18:
            for condition in ADULT_ONLY_CONDITIONS:
                if condition in text_lower:
                    flags.append({
                        "flag_type": "DEMOGRAPHIC",
                        "description": f"Age contradiction: '{ent['text']}' is typically an adult condition but patient is {age} years old.",
                        "severity": "WARNING",
                        "entity": ent["text"],
                        "rule": "AGE_MISMATCH"
                    })

        elif age > 16:
            for condition in PEDIATRIC_ONLY_CONDITIONS:
                if condition in text_lower:
                    flags.append({
                        "flag_type": "DEMOGRAPHIC",
                        "description": f"Age contradiction: '{ent['text']}' is typically a pediatric condition but patient is {age} years old.",
                        "severity": "WARNING",
                        "entity": ent["text"],
                        "rule": "AGE_MISMATCH"
                    })

    if flags:
        logger.warning(f"Demographic rules: {len(flags)} contradictions found.")
    else:
        logger.info("Demographic rules: No contradictions found.")

    return flags
