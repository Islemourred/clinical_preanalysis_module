from typing import List, Dict, Optional
from loguru import logger
from src.ontology.hpo_linker import HPOLinker
from src.ontology.ordo_linker import ORDOLinker

class EntityNormalizer:
    """
    Phase 3 Orchestrator: Normalizes raw extracted entities to standard ontology codes.
    
    Routes each entity to the appropriate ontology:
        - Symptoms/Phenotypes -> HPO (Human Phenotype Ontology)
        - Diseases/Diagnoses  -> ORDO (Orphanet Rare Disease Ontology)
        - Treatments          -> Kept as-is (UMLS linking can be added later)
    
    References:
        - Sun & Tao, 2023 (NER+NEN pipeline: CLAMP + SapBERT + rules)
        - Dong et al., 2021 (UMLS → ORDO mapping)
    """

    def __init__(self, hpo_obo_path: str = None):
        self.hpo_linker = HPOLinker(obo_path=hpo_obo_path)
        self.ordo_linker = ORDOLinker()
        self._hpo_loaded = False

    def load(self):
        """Load all ontologies."""
        self._hpo_loaded = self.hpo_linker.load()
        logger.info("EntityNormalizer ready.")

    def normalize_entity(self, entity: Dict) -> Dict:
        """
        Normalize a single extracted entity by linking it to ontology codes.
        
        Args:
            entity: Dict with keys 'text', 'category', 'confidence'
            
        Returns:
            Updated entity dict with 'normalized_code' and 'ontology' fields added.
        """
        text = entity.get("text", "")
        category = entity.get("category", "")
        
        normalized = entity.copy()
        normalized["normalized_code"] = None
        normalized["ontology"] = None
        normalized["ontology_name"] = None

        if category in ("SYMPTOM",) and self._hpo_loaded:
            result = self.hpo_linker.link(text)
            if result:
                normalized["normalized_code"] = result["hpo_id"]
                normalized["ontology"] = "HPO"
                normalized["ontology_name"] = result["hpo_name"]
                normalized["match_score"] = result["match_score"]
                normalized["match_type"] = result["match_type"]

        elif category in ("DIAGNOSIS",):
            # Try ORDO first (rare diseases)
            result = self.ordo_linker.link(text)
            if result:
                normalized["normalized_code"] = result["ordo_id"]
                normalized["ontology"] = "ORDO"
                normalized["ontology_name"] = result["disease_name"]
                normalized["match_score"] = result["match_score"]
                normalized["match_type"] = result["match_type"]
            elif self._hpo_loaded:
                # Fallback: Some diseases have HPO entries too
                result = self.hpo_linker.link(text)
                if result:
                    normalized["normalized_code"] = result["hpo_id"]
                    normalized["ontology"] = "HPO"
                    normalized["ontology_name"] = result["hpo_name"]
                    normalized["match_score"] = result["match_score"]
                    normalized["match_type"] = result["match_type"]

        elif category in ("TREATMENT",):
            # Treatments are kept as-is for now
            # Full UMLS/RxNorm linking could be added in a future iteration
            normalized["ontology"] = "RAW"
            normalized["ontology_name"] = text

        return normalized

    def normalize_all(self, entities: List[Dict]) -> List[Dict]:
        """
        Normalize a list of extracted entities.
        
        Args:
            entities: List of entity dicts from ClinicalBERT NER.
            
        Returns:
            List of normalized entity dicts.
        """
        normalized = []
        linked_count = 0
        
        for ent in entities:
            norm_ent = self.normalize_entity(ent)
            if norm_ent.get("normalized_code"):
                linked_count += 1
            normalized.append(norm_ent)

        logger.info(f"Normalization complete: {linked_count}/{len(entities)} entities linked to ontologies.")
        return normalized
