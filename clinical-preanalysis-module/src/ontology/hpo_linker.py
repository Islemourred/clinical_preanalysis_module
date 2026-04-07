import os
import warnings
import pronto
from typing import Optional, List, Dict, Tuple
from rapidfuzz import fuzz, process
from loguru import logger

# Suppress pronto parser warnings for malformed OBO entries
warnings.filterwarnings("ignore", category=SyntaxWarning)

class HPOLinker:
    """
    Phase 3.1: Human Phenotype Ontology (HPO) Linker.
    
    Maps extracted symptom/phenotype text to standardized HPO codes.
    HPO is THE reference ontology for rare disease phenotyping.
    
    References:
        - Schaefer et al., 2020 (scoping review of rare disease diagnostics)
        - Dong et al., 2021/2023 (UMLS -> ORDO mapping)
    """

    def __init__(self, obo_path: str = None):
        """
        Args:
            obo_path: Path to the locally downloaded hp.obo file.
                      If None, tries default location.
        """
        if obo_path is None:
            base = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            obo_path = os.path.join(base, "data", "ontologies", "hp.obo")
        
        self.obo_path = obo_path
        self.ontology = None
        self.term_index = {}  # name -> (HPO_ID, name)
        self.synonym_index = {}  # synonym -> (HPO_ID, name)

    def load(self):
        """Load and index the HPO ontology from OBO file."""
        if not os.path.exists(self.obo_path):
            logger.warning(f"HPO file not found at {self.obo_path}. Linker will use fuzzy matching only.")
            return False

        logger.info(f"Loading HPO ontology from {self.obo_path}...")
        try:
            self.ontology = pronto.Ontology(self.obo_path)
        except SyntaxError as e:
            logger.warning(f"HPO OBO file has syntax issues: {e}. Attempting lenient parse...")
            try:
                # Try with import_depth=0 for a more lenient parse
                self.ontology = pronto.Ontology(self.obo_path, import_depth=0)
            except Exception as e2:
                logger.error(f"Could not parse HPO file: {e2}. Linker will work without HPO.")
                return False

        # Build searchable indexes
        count = 0
        for term in self.ontology.terms():
            term_id = str(term.id)
            term_name = str(term.name).lower()
            
            # Index the primary name
            self.term_index[term_name] = (term_id, str(term.name))
            count += 1

            # Index all synonyms
            for syn in term.synonyms:
                syn_text = str(syn.description).lower()
                self.synonym_index[syn_text] = (term_id, str(term.name))

        logger.success(f"HPO loaded: {count} terms, {len(self.synonym_index)} synonyms indexed.")
        return True

    def link(self, text: str, threshold: int = 75) -> Optional[Dict]:
        """
        Find the best HPO match for an extracted symptom text.
        
        Args:
            text: The raw symptom text (e.g., "stretchy skin")
            threshold: Minimum fuzzy match score (0-100)
            
        Returns:
            Dict with hpo_id, hpo_name, match_score, or None if no match.
        """
        text_lower = text.lower().strip()

        # 1. Exact match in primary terms
        if text_lower in self.term_index:
            hpo_id, hpo_name = self.term_index[text_lower]
            return {"hpo_id": hpo_id, "hpo_name": hpo_name, "match_score": 100, "match_type": "exact"}

        # 2. Exact match in synonyms
        if text_lower in self.synonym_index:
            hpo_id, hpo_name = self.synonym_index[text_lower]
            return {"hpo_id": hpo_id, "hpo_name": hpo_name, "match_score": 100, "match_type": "synonym"}

        # 3. Fuzzy matching against all term names
        all_names = list(self.term_index.keys()) + list(self.synonym_index.keys())
        if not all_names:
            return None

        best_match = process.extractOne(text_lower, all_names, scorer=fuzz.token_sort_ratio)
        
        if best_match and best_match[1] >= threshold:
            matched_text = best_match[0]
            if matched_text in self.term_index:
                hpo_id, hpo_name = self.term_index[matched_text]
            else:
                hpo_id, hpo_name = self.synonym_index[matched_text]
            
            return {
                "hpo_id": hpo_id,
                "hpo_name": hpo_name,
                "match_score": best_match[1],
                "match_type": "fuzzy"
            }

        return None

    def get_ancestors(self, hpo_id: str) -> List[str]:
        """Get all parent/ancestor HPO IDs for a given term (useful for rules)."""
        if self.ontology is None:
            return []
        try:
            term = self.ontology.get(hpo_id)
            if term:
                return [str(a.id) for a in term.superclasses(distance=None)]
        except Exception:
            pass
        return []

    def are_contradictory(self, hpo_id_1: str, hpo_id_2: str) -> bool:
        """
        Check if two HPO terms are contradictory (e.g., Hyperglycemia vs Hypoglycemia).
        Uses ontology hierarchy: if they share a common parent but are siblings, 
        they may represent opposite phenotypes.
        """
        if self.ontology is None:
            return False
        
        try:
            term1 = self.ontology.get(hpo_id_1)
            term2 = self.ontology.get(hpo_id_2)
            if not term1 or not term2:
                return False

            # Get immediate parents
            parents1 = {str(p.id) for p in term1.superclasses(distance=1) if str(p.id) != hpo_id_1}
            parents2 = {str(p.id) for p in term2.superclasses(distance=1) if str(p.id) != hpo_id_2}
            
            # If they share a direct parent, they might be opposing conditions
            shared = parents1 & parents2
            if shared and hpo_id_1 != hpo_id_2:
                return True
        except Exception:
            pass
        
        return False


if __name__ == "__main__":
    linker = HPOLinker()
    if linker.load():
        # Test symptom mapping
        test_symptoms = [
            "joint hypermobility",
            "stretchy skin",
            "chronic cough",
            "hyperglycemia",
            "fast heart rate",
        ]
        for symptom in test_symptoms:
            result = linker.link(symptom)
            if result:
                print(f"  \"{symptom}\" => {result['hpo_id']} ({result['hpo_name']}) [{result['match_type']}, score={result['match_score']}]")
            else:
                print(f"  \"{symptom}\" => NO MATCH")
