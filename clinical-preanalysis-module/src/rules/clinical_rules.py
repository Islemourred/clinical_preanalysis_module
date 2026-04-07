from typing import List, Dict, Tuple
from loguru import logger

# Pairs of phenotypes/symptoms that are medically contradictory
# If both appear in the same patient record, it's a clinical inconsistency
CONTRADICTORY_PAIRS = [
    # Glucose disorders
    ("hyperglycemia", "hypoglycemia"),
    ("high blood sugar", "low blood sugar"),
    
    # Blood pressure
    ("hypertension", "hypotension"),
    ("high blood pressure", "low blood pressure"),
    
    # Thyroid
    ("hyperthyroidism", "hypothyroidism"),
    
    # Weight
    ("obesity", "cachexia"),
    ("weight gain", "weight loss"),
    ("anorexia", "polyphagia"),
    
    # Temperature
    ("hyperthermia", "hypothermia"),
    ("fever", "hypothermia"),
    
    # Heart rate
    ("tachycardia", "bradycardia"),
    ("fast heart rate", "slow heart rate"),
    
    # Respiratory
    ("hyperventilation", "hypoventilation"),
    
    # Electrolytes
    ("hyperkalemia", "hypokalemia"),
    ("hypernatremia", "hyponatremia"),
    ("hypercalcemia", "hypocalcemia"),
    
    # Coagulation
    ("thrombocytosis", "thrombocytopenia"),
    
    # Renal
    ("polyuria", "oliguria"),
    ("polyuria", "anuria"),
    
    # Consciousness
    ("insomnia", "hypersomnia"),
    
    # Vision
    ("myopia", "hyperopia"),
]

# Conditions that are mutually exclusive (you can't have both simultaneously)
MUTUALLY_EXCLUSIVE_DIAGNOSES = [
    ("type 1 diabetes", "type 2 diabetes"),
    ("left-sided heart failure", "biventricular heart failure"),
]


def check_clinical_rules(entities: List[Dict], raw_text: str = "") -> List[Dict]:
    """
    Phase 4.3: Clinical/Phenotype Inconsistency Detection.
    
    Detects contradictions between symptoms/diagnoses that are
    medically impossible to co-exist simultaneously.
    
    Example: A patient cannot have both "Hyperglycemia" AND "Hypoglycemia" 
    at the exact same point in time.
    
    Args:
        entities: Normalized entity list.
        raw_text: Original clinical text (for additional pattern matching).
        
    Returns:
        List of ValidationFlag dicts.
    """
    flags = []
    
    # Build a set of all entity texts (lowercased) for fast lookup
    entity_texts = set()
    for ent in entities:
        entity_texts.add(ent.get("text", "").lower())
        # Also add ontology name if available
        if ent.get("ontology_name"):
            entity_texts.add(ent["ontology_name"].lower())
    
    # Also check the raw text for keyword presence
    raw_lower = raw_text.lower()

    # Check each contradictory pair
    for term_a, term_b in CONTRADICTORY_PAIRS:
        found_a = term_a in entity_texts or term_a in raw_lower
        found_b = term_b in entity_texts or term_b in raw_lower
        
        if found_a and found_b:
            flags.append({
                "flag_type": "CLINICAL",
                "description": (
                    f"Phenotype contradiction: '{term_a}' and '{term_b}' "
                    f"are medically contradictory and cannot co-exist simultaneously."
                ),
                "severity": "CRITICAL",
                "entity": f"{term_a} vs {term_b}",
                "rule": "CONTRADICTORY_PHENOTYPES"
            })

    # Check mutually exclusive diagnoses
    for diag_a, diag_b in MUTUALLY_EXCLUSIVE_DIAGNOSES:
        found_a = diag_a in entity_texts or diag_a in raw_lower
        found_b = diag_b in entity_texts or diag_b in raw_lower
        
        if found_a and found_b:
            flags.append({
                "flag_type": "CLINICAL",
                "description": (
                    f"Diagnostic contradiction: '{diag_a}' and '{diag_b}' "
                    f"are mutually exclusive diagnoses."
                ),
                "severity": "CRITICAL",
                "entity": f"{diag_a} vs {diag_b}",
                "rule": "MUTUALLY_EXCLUSIVE_DIAGNOSES"
            })

    # Check for drug-condition contradictions in raw text
    # Example: prescribing a beta-blocker to a patient with bradycardia
    DRUG_CONDITION_CONFLICTS = [
        ("metformin", "renal failure", "Metformin is contraindicated in renal failure"),
        ("beta-blocker", "bradycardia", "Beta-blockers can worsen bradycardia"),
        ("aspirin", "hemophilia", "Aspirin is contraindicated in hemophilia (bleeding risk)"),
        ("warfarin", "thrombocytopenia", "Warfarin with thrombocytopenia increases bleeding risk"),
    ]
    
    for drug, condition, explanation in DRUG_CONDITION_CONFLICTS:
        if drug in raw_lower and condition in raw_lower:
            flags.append({
                "flag_type": "CLINICAL",
                "description": f"Drug-condition conflict: {explanation}.",
                "severity": "WARNING",
                "entity": f"{drug} + {condition}",
                "rule": "DRUG_CONDITION_CONFLICT"
            })

    if flags:
        logger.warning(f"Clinical rules: {len(flags)} contradictions found.")
    else:
        logger.info("Clinical rules: No contradictions found.")

    return flags
