import json
import os
from typing import List, Dict
from datetime import datetime
from loguru import logger

from src.utils.text_cleaner import ClinicalTextCleaner
from src.ner.clinical_bert_extractor import ClinicalBERTExtractor
from src.normalization.entity_normalizer import EntityNormalizer
from src.rules.rule_engine import RuleEngine
from src.structuring.models import (
    ClinicalNote, StructuredPatientRecord, MedicalEntity, ValidationFlag
)


class HybridPipeline:
    """
    Phase 5: The Complete Hybrid Clinical Pre-Analysis Pipeline.
    
    This is the MAIN class of the entire project. It orchestrates:
        1. Text Cleaning (Pre-processing)
        2. ClinicalBERT NER (Deep Learning extraction)
        3. Ontology Normalization (HPO + ORDO linking)
        4. Rule-Based Validation (Inconsistency detection)
        5. Structured Output Generation (JSON patient record)
    
    Architecture: DL (ClinicalBERT) + Rules (Expert System) + Ontologies (HPO/ORDO)
    
    References:
        - Borisova et al., 2021 (Hybrid structuring)
        - Kim et al., 2021 (CT-BERT hybrid)
        - Xu et al., 2025 (ClinicalBERT + KG + BiLSTM-CRF)
    """

    def __init__(self, model_name: str = "d4data/biomedical-ner-all",
                 hpo_path: str = None):
        logger.info("=" * 60)
        logger.info("INITIALIZING HYBRID CLINICAL PRE-ANALYSIS PIPELINE")
        logger.info("=" * 60)

        # Phase 1: Text Cleaner
        self.cleaner = ClinicalTextCleaner()
        logger.info("[1/4] Text Cleaner ready.")

        # Phase 2: ClinicalBERT NER
        self.extractor = ClinicalBERTExtractor(model_name=model_name)
        logger.info("[2/4] ClinicalBERT Extractor initialized (lazy loading).")

        # Phase 3: Ontology Normalizer
        self.normalizer = EntityNormalizer(hpo_obo_path=hpo_path)
        self.normalizer.load()
        logger.info("[3/4] Ontology Normalizer ready.")

        # Phase 4: Rule Engine
        self.rule_engine = RuleEngine()
        logger.info("[4/4] Rule Engine ready.")

        logger.success("Pipeline fully initialized.")

    def analyze(self, note: ClinicalNote) -> StructuredPatientRecord:
        """
        Run the full hybrid analysis on a single clinical note.
        
        Args:
            note: A ClinicalNote Pydantic model.
            
        Returns:
            StructuredPatientRecord with entities, codes, and validation flags.
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"ANALYZING NOTE: {note.note_id}")
        logger.info(f"Patient: {note.patient.patient_id} | Age: {note.patient.age} | Gender: {note.patient.gender}")
        logger.info(f"{'='*60}")

        # STEP 1: Clean the text
        cleaned_text = self.cleaner.clean_text(note.raw_text)
        logger.info(f"[Step 1] Text cleaned: {len(note.raw_text)} -> {len(cleaned_text)} chars")

        # STEP 2: Extract entities with ClinicalBERT
        raw_entities = self.extractor.extract_entities(cleaned_text)
        logger.info(f"[Step 2] ClinicalBERT extracted {len(raw_entities)} entities")

        # STEP 3: Normalize entities via ontologies
        normalized_entities = self.normalizer.normalize_all(raw_entities)
        logger.info(f"[Step 3] Ontology normalization complete")

        # STEP 4: Run rule-based validation
        patient_dict = note.patient.model_dump(mode="json")
        visit_date_str = str(note.date_of_visit)

        validation_flags = self.rule_engine.validate(
            patient=patient_dict,
            entities=normalized_entities,
            raw_text=note.raw_text,
            visit_date=visit_date_str
        )
        logger.info(f"[Step 4] Validation complete: {len(validation_flags)} flags")

        # STEP 5: Build structured output
        symptoms = []
        diagnoses = []
        treatments = []

        for ent in normalized_entities:
            me = MedicalEntity(
                text=ent["text"],
                category=ent["category"],
                confidence=ent.get("confidence", 1.0),
                normalized_code=ent.get("normalized_code"),
                ontology=ent.get("ontology")
            )
            if ent["category"] == "SYMPTOM":
                symptoms.append(me)
            elif ent["category"] == "DIAGNOSIS":
                diagnoses.append(me)
            elif ent["category"] == "TREATMENT":
                treatments.append(me)

        flags = [
            ValidationFlag(
                flag_type=f["flag_type"],
                description=f["description"],
                severity=f["severity"]
            ) for f in validation_flags
        ]

        has_critical = any(f.severity == "CRITICAL" for f in flags)

        record = StructuredPatientRecord(
            note_id=note.note_id,
            patient=note.patient,
            extracted_symptoms=symptoms,
            extracted_diagnoses=diagnoses,
            extracted_treatments=treatments,
            validation_flags=flags,
            is_valid=not has_critical
        )

        status = "[X] INVALID" if has_critical else "[OK] VALID"
        logger.info(f"[Result] Record {note.note_id}: {status} | "
                     f"{len(symptoms)} symptoms, {len(diagnoses)} diagnoses, "
                     f"{len(treatments)} treatments, {len(flags)} flags")

        return record

    def analyze_batch(self, notes: List[ClinicalNote]) -> List[StructuredPatientRecord]:
        """Analyze multiple clinical notes."""
        results = []
        for i, note in enumerate(notes):
            logger.info(f"\n--- Processing note {i+1}/{len(notes)} ---")
            record = self.analyze(note)
            results.append(record)

        # Summary
        valid = sum(1 for r in results if r.is_valid)
        invalid = len(results) - valid
        logger.success(f"\nBATCH COMPLETE: {len(results)} notes | {valid} valid | {invalid} invalid")
        return results

    def export_results(self, records: List[StructuredPatientRecord], output_path: str):
        """Export structured results to JSON."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        data = [r.model_dump(mode="json") for r in records]
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, default=str)
        logger.success(f"Results exported to {output_path}")


if __name__ == "__main__":
    # Quick integration test with mock data
    from src.structuring.models import PatientDemographics
    from datetime import date

    pipeline = HybridPipeline()

    test_note = ClinicalNote(
        note_id="TEST_001",
        patient=PatientDemographics(patient_id="P_TEST", age=25, gender="F"),
        date_of_visit=date.today(),
        raw_text=(
            "Patient presents with severe joint hypermobility, chronic "
            "musculoskeletal pain, and highly elastic skin. Reports a history "
            "of frequent joint dislocations. Suspected Ehlers-Danlos Syndrome. "
            "Recommend genetic testing and physical therapy."
        ),
        specialty="Genetics"
    )

    result = pipeline.analyze(test_note)
    print(json.dumps(result.model_dump(mode="json"), indent=2, default=str))
