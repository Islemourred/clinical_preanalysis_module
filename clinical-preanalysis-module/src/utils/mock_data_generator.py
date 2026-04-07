import json
import os
from datetime import date
import random
from src.structuring.models import ClinicalNote, PatientDemographics

def generate_mock_data():
    notes = [
        # 1. Normal Ehlers-Danlos Syndrome (Rare Disease) Case
        {
            "note_id": "NOTE_001",
            "patient": {"patient_id": "P_1001", "age": 25, "gender": "F", "dob": "2001-05-14"},
            "date_of_visit": "2026-04-07",
            "specialty": "Genetics",
            "raw_text": "Patient presents with severe joint hypermobility, chronic musculoskeletal pain, and highly elastic skin. Reports a history of frequent joint dislocations. Suspected Ehlers-Danlos Syndrome (EDS). Recommend genetic testing and physical therapy."
        },
        # 2. Normal Cystic Fibrosis Case
        {
            "note_id": "NOTE_002",
            "patient": {"patient_id": "P_1002", "age": 12, "gender": "M", "dob": "2014-08-22"},
            "date_of_visit": "2026-03-15",
            "specialty": "Pulmonology",
            "raw_text": "12-year-old male with persistent chronic cough, frequent lung infections, and wheezing. Family history of Cystic Fibrosis. Ordered a sweat chloride test. Prescribed inhaled antibiotics and chest physical therapy."
        },
        # 3. CONTRADICTION CASE - Demographic Contradiction (Male with Ovarian Cyst)
        {
            "note_id": "NOTE_003",
            "patient": {"patient_id": "P_1003", "age": 45, "gender": "M", "dob": "1981-11-03"},
            "date_of_visit": "2026-04-01",
            "specialty": "General Medicine",
            "raw_text": "Patient comes in complaining of lower right abdominal pain. CT scan reveals a ruptured ovarian cyst. Scheduled for immediate laparoscopic surgery."
        },
        # 4. CONTRADICTION CASE - Phenotype Contradiction (Hyperglycemia + Hypoglycemia)
        {
            "note_id": "NOTE_004",
            "patient": {"patient_id": "P_1004", "age": 30, "gender": "F", "dob": "1996-01-10"},
            "date_of_visit": "2026-04-05",
            "specialty": "Endocrinology",
            "raw_text": "Patient with suspected metabolic disorder. Lab results indicate severe morning hypoglycemia, but the patient simultaneously presents with extreme chronic hyperglycemia. Requires continuous glucose monitoring."
        },
        # 5. CONTRADICTION CASE - Temporal Contradiction (Surgery before birth)
        {
            "note_id": "NOTE_005",
            "patient": {"patient_id": "P_1005", "age": 5, "gender": "M", "dob": "2021-02-15"},
            "date_of_visit": "2026-04-06",
            "specialty": "Cardiology",
            "raw_text": "Pediatric patient presenting for follow-up on congenital heart defect. Patient underwent open heart surgery for VSD repair in 2018. Currently experiencing mild palpitations."
        }
    ]

    print("Generating Mock Clinical Notes...")
    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "raw")
    os.makedirs(output_dir, exist_ok=True)
    
    saved_notes = []
    
    for data in notes:
        # Validate data using Pydantic model
        note = ClinicalNote(**data)
        saved_notes.append(note.model_dump(mode="json"))

    output_file = os.path.join(output_dir, "mock_clinical_notes.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(saved_notes, f, indent=4)
        
    print(f"✅ Successfully generated {len(saved_notes)} mock clinical notes!")
    print(f"📁 Saved to: {output_file}")

if __name__ == "__main__":
    generate_mock_data()
