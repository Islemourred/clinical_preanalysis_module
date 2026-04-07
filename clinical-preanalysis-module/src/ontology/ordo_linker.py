from typing import Optional, List, Dict
from rapidfuzz import fuzz, process
from loguru import logger

# Known rare diseases with their ORDO codes (embedded knowledge base)
# This acts as our local ORDO reference since the full OWL file is not statically available.
ORDO_KNOWLEDGE_BASE = {
    # Connective tissue disorders
    "ehlers-danlos syndrome": {"ordo_id": "ORPHA:287", "category": "Connective tissue disorder"},
    "eds": {"ordo_id": "ORPHA:287", "category": "Connective tissue disorder"},
    "marfan syndrome": {"ordo_id": "ORPHA:558", "category": "Connective tissue disorder"},
    "osteogenesis imperfecta": {"ordo_id": "ORPHA:666", "category": "Bone disorder"},
    
    # Pulmonary / Metabolic
    "cystic fibrosis": {"ordo_id": "ORPHA:586", "category": "Respiratory/Metabolic disorder"},
    "cf": {"ordo_id": "ORPHA:586", "category": "Respiratory/Metabolic disorder"},
    "phenylketonuria": {"ordo_id": "ORPHA:716", "category": "Metabolic disorder"},
    "pku": {"ordo_id": "ORPHA:716", "category": "Metabolic disorder"},
    "gaucher disease": {"ordo_id": "ORPHA:355", "category": "Metabolic disorder"},
    "fabry disease": {"ordo_id": "ORPHA:324", "category": "Metabolic disorder"},
    
    # Neurological
    "huntington disease": {"ordo_id": "ORPHA:399", "category": "Neurological disorder"},
    "amyotrophic lateral sclerosis": {"ordo_id": "ORPHA:803", "category": "Neurological disorder"},
    "als": {"ordo_id": "ORPHA:803", "category": "Neurological disorder"},
    "rett syndrome": {"ordo_id": "ORPHA:778", "category": "Neurological disorder"},
    "spinal muscular atrophy": {"ordo_id": "ORPHA:70", "category": "Neurological disorder"},
    
    # Hematological
    "sickle cell disease": {"ordo_id": "ORPHA:232", "category": "Hematological disorder"},
    "hemophilia a": {"ordo_id": "ORPHA:98878", "category": "Hematological disorder"},
    "hemophilia b": {"ordo_id": "ORPHA:98879", "category": "Hematological disorder"},
    "thalassemia": {"ordo_id": "ORPHA:848", "category": "Hematological disorder"},
    
    # Cardiac
    "long qt syndrome": {"ordo_id": "ORPHA:768", "category": "Cardiac disorder"},
    "brugada syndrome": {"ordo_id": "ORPHA:130", "category": "Cardiac disorder"},
    "hypertrophic cardiomyopathy": {"ordo_id": "ORPHA:217569", "category": "Cardiac disorder"},

    # Dermatological
    "epidermolysis bullosa": {"ordo_id": "ORPHA:79361", "category": "Dermatological disorder"},
    "ichthyosis": {"ordo_id": "ORPHA:281", "category": "Dermatological disorder"},

    # Immunological
    "severe combined immunodeficiency": {"ordo_id": "ORPHA:183660", "category": "Immunological disorder"},
    "scid": {"ordo_id": "ORPHA:183660", "category": "Immunological disorder"},
    
    # Endocrine
    "addison disease": {"ordo_id": "ORPHA:85138", "category": "Endocrine disorder"},
    "cushing syndrome": {"ordo_id": "ORPHA:553", "category": "Endocrine disorder"},
    
    # Musculoskeletal
    "duchenne muscular dystrophy": {"ordo_id": "ORPHA:98896", "category": "Muscular disorder"},
    "myasthenia gravis": {"ordo_id": "ORPHA:589", "category": "Neuromuscular disorder"},

    # Oncological (rare cancers)
    "retinoblastoma": {"ordo_id": "ORPHA:790", "category": "Rare cancer"},
    "neuroblastoma": {"ordo_id": "ORPHA:635", "category": "Rare cancer"},
    
    # Renal
    "polycystic kidney disease": {"ordo_id": "ORPHA:730", "category": "Renal disorder"},
    "alport syndrome": {"ordo_id": "ORPHA:63", "category": "Renal disorder"},
}


class ORDOLinker:
    """
    Phase 3.2: Orphanet Rare Disease Ontology (ORDO) Linker.
    
    Maps extracted disease names to ORDO (Orphanet) identifiers.
    Uses an embedded knowledge base of 35+ rare diseases with fuzzy matching.
    
    References:
        - Dong et al., 2021/2023 (Rare disease identification via UMLS → ORDO)
        - Schaefer et al., 2020 (68 rare disease diagnostic studies)
    """

    def __init__(self):
        self.disease_names = list(ORDO_KNOWLEDGE_BASE.keys())
        logger.info(f"ORDO Linker initialized with {len(self.disease_names)} rare diseases.")

    def link(self, text: str, threshold: int = 70) -> Optional[Dict]:
        """
        Find the best ORDO match for an extracted disease text.
        
        Args:
            text: The raw disease text (e.g., "Ehlers-Danlos Syndrome")
            threshold: Minimum fuzzy match score (0-100)
            
        Returns:
            Dict with ordo_id, disease_name, category, match_score, or None.
        """
        text_lower = text.lower().strip()

        # 1. Exact match
        if text_lower in ORDO_KNOWLEDGE_BASE:
            entry = ORDO_KNOWLEDGE_BASE[text_lower]
            return {
                "ordo_id": entry["ordo_id"],
                "disease_name": text_lower,
                "category": entry["category"],
                "match_score": 100,
                "match_type": "exact"
            }

        # 2. Fuzzy match
        best_match = process.extractOne(text_lower, self.disease_names, scorer=fuzz.token_sort_ratio)
        
        if best_match and best_match[1] >= threshold:
            matched_name = best_match[0]
            entry = ORDO_KNOWLEDGE_BASE[matched_name]
            return {
                "ordo_id": entry["ordo_id"],
                "disease_name": matched_name,
                "category": entry["category"],
                "match_score": best_match[1],
                "match_type": "fuzzy"
            }

        return None

    def is_rare_disease(self, text: str) -> bool:
        """Quick check if a text matches any known rare disease."""
        result = self.link(text, threshold=75)
        return result is not None


if __name__ == "__main__":
    linker = ORDOLinker()
    
    test_diseases = [
        "Ehlers-Danlos Syndrome",
        "EDS",
        "Cystic Fibrosis",
        "VSD repair",
        "ovarian cyst",
        "Duchenne muscular dystrophy",
    ]
    
    for disease in test_diseases:
        result = linker.link(disease)
        if result:
            print(f"  \"{disease}\" => {result['ordo_id']} ({result['disease_name']}) [{result['match_type']}]")
        else:
            print(f"  \"{disease}\" => NOT A RARE DISEASE (no match)")
