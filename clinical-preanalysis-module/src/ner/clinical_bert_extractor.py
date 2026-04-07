import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from typing import List, Dict
from loguru import logger

class ClinicalBERTExtractor:
    """
    Phase 2: Deep Learning NER Extractor using ClinicalBERT.
    
    Uses a pre-trained biomedical NER model from HuggingFace to extract
    medical entities (symptoms, diseases, treatments) from clinical text.
    
    References:
        - Alsentzer et al., 2019 (ClinicalBERT)
        - Li et al., 2022 (PubMedBERT comparison)
        - Xu et al., 2025 (ClinicalBERT + KG + BiLSTM-CRF)
    """

    # Map of NER label categories to our pipeline's entity types
    LABEL_MAP = {
        "B-DISEASE": "DIAGNOSIS",
        "I-DISEASE": "DIAGNOSIS",
        "B-CHEMICAL": "TREATMENT",
        "I-CHEMICAL": "TREATMENT",
        "B-GENE": "GENE",
        "I-GENE": "GENE",
        # Generic fallback for other biomedical NER models
        "B-problem": "SYMPTOM",
        "I-problem": "SYMPTOM",
        "B-treatment": "TREATMENT",
        "I-treatment": "TREATMENT",
        "B-test": "TEST",
        "I-test": "TEST",
    }

    def __init__(self, model_name: str = "d4data/biomedical-ner-all"):
        """
        Initialize the ClinicalBERT-based NER extractor.
        
        Args:
            model_name: HuggingFace model ID. Options include:
                - "d4data/biomedical-ner-all" (Broad biomedical NER - recommended)
                - "emilyalsentzer/Bio_ClinicalBERT" (ClinicalBERT base)
                - "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract" (PubMedBERT)
        """
        self.model_name = model_name
        self.ner_pipeline = None
        logger.info(f"Initializing ClinicalBERT Extractor with model: {model_name}")

    def load_model(self):
        """Download and load the model from HuggingFace."""
        logger.info(f"Loading model '{self.model_name}' from HuggingFace...")
        
        self.ner_pipeline = pipeline(
            "ner",
            model=self.model_name,
            tokenizer=self.model_name,
            aggregation_strategy="simple",  # Merges sub-word tokens into full entities
            device=0 if torch.cuda.is_available() else -1
        )
        
        device_name = "CUDA GPU" if torch.cuda.is_available() else "CPU"
        logger.success(f"Model loaded successfully on {device_name}.")

    def extract_entities(self, text: str) -> List[Dict]:
        """
        Extract medical entities from a single clinical text.
        
        Args:
            text: The cleaned clinical note text.
            
        Returns:
            List of entity dicts with keys: text, category, confidence, start, end
        """
        if self.ner_pipeline is None:
            self.load_model()

        # Run NER inference
        raw_entities = self.ner_pipeline(text)

        # Map raw NER labels to our standardized categories
        entities = []
        for ent in raw_entities:
            label = ent.get("entity_group", ent.get("entity", "UNKNOWN"))
            
            # Map to our category system
            category = self.LABEL_MAP.get(label, None)
            if category is None:
                # Fallback: try to infer from label name
                label_upper = label.upper()
                if "DISEASE" in label_upper or "PROBLEM" in label_upper:
                    category = "DIAGNOSIS"
                elif "CHEMICAL" in label_upper or "DRUG" in label_upper or "TREATMENT" in label_upper:
                    category = "TREATMENT"
                elif "GENE" in label_upper or "PROTEIN" in label_upper:
                    category = "GENE"
                else:
                    category = "SYMPTOM"  # Default: treat unknown biomedical entities as symptoms

            entities.append({
                "text": ent["word"].strip(),
                "category": category,
                "confidence": round(float(ent["score"]), 4),
                "start": ent.get("start", 0),
                "end": ent.get("end", 0),
            })

        logger.info(f"Extracted {len(entities)} entities from text ({len(text)} chars).")
        return entities

    def extract_batch(self, texts: List[str]) -> List[List[Dict]]:
        """
        Extract entities from multiple clinical notes.
        
        Args:
            texts: List of cleaned clinical note texts.
            
        Returns:
            List of entity lists (one per input text).
        """
        if self.ner_pipeline is None:
            self.load_model()

        results = []
        for i, text in enumerate(texts):
            logger.info(f"Processing note {i+1}/{len(texts)}...")
            entities = self.extract_entities(text)
            results.append(entities)

        logger.success(f"Batch extraction complete: {len(results)} notes processed.")
        return results


if __name__ == "__main__":
    # Quick test
    extractor = ClinicalBERTExtractor()
    
    test_text = (
        "Patient presents with severe joint hypermobility, chronic musculoskeletal pain, "
        "and highly elastic skin. Reports a history of frequent joint dislocations. "
        "Suspected Ehlers-Danlos Syndrome. Recommend genetic testing and physical therapy."
    )
    
    print("Loading model (first run downloads ~400MB)...")
    entities = extractor.extract_entities(test_text)
    
    print(f"\n{'='*60}")
    print(f"EXTRACTED ENTITIES ({len(entities)} found):")
    print(f"{'='*60}")
    for ent in entities:
        print(f"  [{ent['category']:12s}] \"{ent['text']}\"  (confidence: {ent['confidence']:.2%})")
