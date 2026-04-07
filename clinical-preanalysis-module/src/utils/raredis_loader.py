import os
import glob
from datetime import date
from typing import List
from src.structuring.models import ClinicalNote, PatientDemographics, MedicalEntity

def load_raredis_corpus(corpus_dir: str, limit: int = 100) -> List[ClinicalNote]:
    """
    Adapter to parse the RareDis Corpus format.
    RareDis typically uses the BRAT format (.txt files for raw notes, 
    and .ann files for annotated entities).
    """
    notes = []
    
    # Check for text files in the directory
    txt_files = glob.glob(os.path.join(corpus_dir, "*.txt"))
    if not txt_files:
        print(f"⚠️ Could not find RareDis .txt files at {corpus_dir}.")
        print("Note: The RareDis corpus is subject to data utility agreements.")
        return []
        
    for i, txt_path in enumerate(txt_files[:limit]):
        # Read the raw text
        with open(txt_path, 'r', encoding='utf-8') as f:
            raw_text = f.read()
            
        base_name = os.path.basename(txt_path).replace('.txt', '')
        
        # Demographics are generally anonymized in RareDis
        patient = PatientDemographics(
            patient_id=f"RAREDIS_{base_name}",
            age=30, # Defaulting for struct purposes
            gender="U"
        )
        
        # Create pipeline-ready Clinical Note
        note = ClinicalNote(
            note_id=f"RAREDIS_NOTE_{base_name}",
            patient=patient,
            date_of_visit=date.today(),
            raw_text=raw_text,
            specialty="Rare Disease Registry"
        )
        
        # Optional: Parse .ann files if evaluating NER
        ann_path = txt_path.replace('.txt', '.ann')
        if os.path.exists(ann_path):
            with open(ann_path, 'r', encoding='utf-8') as f:
                # E.g.: T1  Disease 10 20  Cystic Fibrosis
                pass # Logic to parse BRAT annotations would go here during Evaluation Phase.

        notes.append(note)

    print(f"✅ Successfully prepared {len(notes)} notes from RareDis structure.")
    return notes
