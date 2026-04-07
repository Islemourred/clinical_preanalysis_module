from typing import List, Dict
from loguru import logger
from src.rules.demographic_rules import check_demographic_rules
from src.rules.temporal_rules import check_temporal_rules
from src.rules.clinical_rules import check_clinical_rules


class RuleEngine:
    """
    Phase 4 Orchestrator: Runs ALL rule-based validation checks.
    
    This is the core original contribution of the project.
    It combines demographic, temporal, and clinical rules to detect
    inconsistencies that Deep Learning models cannot catch.
    
    Architecture: Expert System (Rule-Based) complementing Neural NER.
    
    References:
        - Borisova et al., 2021 (Hybrid clinical text structuring)
        - Kim et al., 2021 (CT-BERT hybrid approach)
    """

    def validate(self, patient: Dict, entities: List[Dict],
                 raw_text: str, visit_date: str) -> List[Dict]:
        """
        Run the complete validation suite on a clinical record.
        
        Args:
            patient: Patient demographics dict.
            entities: List of normalized entity dicts from Phase 3.
            raw_text: Original clinical note text.
            visit_date: Date of the clinical visit (ISO string).
            
        Returns:
            List of all ValidationFlag dicts found across all rule types.
        """
        logger.info("=" * 50)
        logger.info("RULE ENGINE: Starting validation...")
        logger.info("=" * 50)

        all_flags = []

        # Phase 4.1: Demographic Rules
        demo_flags = check_demographic_rules(patient, entities)
        all_flags.extend(demo_flags)

        # Phase 4.2: Temporal Rules
        temp_flags = check_temporal_rules(patient, raw_text, visit_date)
        all_flags.extend(temp_flags)

        # Phase 4.3: Clinical/Phenotype Rules
        clin_flags = check_clinical_rules(entities, raw_text)
        all_flags.extend(clin_flags)

        # Summary
        critical = sum(1 for f in all_flags if f["severity"] == "CRITICAL")
        warnings = sum(1 for f in all_flags if f["severity"] == "WARNING")
        
        logger.info(f"Validation complete: {len(all_flags)} total flags "
                     f"({critical} CRITICAL, {warnings} WARNING)")

        return all_flags
