import pandas as pd
from datetime import datetime
from typing import List
from src.structuring.models import ClinicalNote, PatientDemographics

def load_mimic_notes(csv_path: str, limit: int = 100) -> List[ClinicalNote]:
    """
    Adapter to parse the MIMIC-III 'NOTEEVENTS.csv' file and convert it
    into our pipeline's standardized Pydantic models.
    
    Expected format of NOTEEVENTS.csv:
    SUBJECT_ID, HADM_ID, CHARTDATE, CATEGORY, DESCRIPTION, TEXT
    """
    notes = []
    try:
        # Load the CSV (using pandas for robust parsing of multiline text)
        df = pd.read_csv(csv_path, nrows=limit)
        
        for idx, row in df.iterrows():
            # In MIMIC-III, deep demographics come from the PATIENTS table.
            # We use placeholder data if we only have NOTEEVENTS.
            subject_id = str(row.get('SUBJECT_ID', f'UNKNOWN_{idx}'))
            raw_text = str(row.get('TEXT', ''))
            
            # Convert CHARTDATE safely
            date_str = str(row.get('CHARTDATE', '2000-01-01'))
            try:
                visit_date = datetime.strptime(date_str, '%Y-%m-%d').date()
            except ValueError:
                visit_date = datetime.strptime('2000-01-01', '%Y-%m-%d').date()

            # Create standard Demographics block
            patient = PatientDemographics(
                patient_id=f"MIMIC_{subject_id}",
                age=0,  # Would require joining with PATIENTS.csv for DOB
                gender="U" # Unknown without PATIENTS.csv
            )

            # Create pipeline-ready Clinical Note
            note = ClinicalNote(
                note_id=f"MIMIC_NOTE_{row.get('ROW_ID', idx)}",
                patient=patient,
                date_of_visit=visit_date,
                raw_text=raw_text,
                specialty=str(row.get('CATEGORY', 'Discharge summary'))
            )
            notes.append(note)
            
        print(f"✅ Successfully prepared {len(notes)} notes from MIMIC structure.")
        return notes
        
    except FileNotFoundError:
        print(f"⚠️ Could not find MIMIC data at {csv_path}.")
        print("Note: MIMIC-III requires PhysioNet credentialing to download.")
        return []
