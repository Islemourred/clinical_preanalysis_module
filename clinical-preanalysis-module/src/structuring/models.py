from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import date

# =================================================================
# 1. Base Entities (Representing extracted and normalized concepts)
# =================================================================

class MedicalEntity(BaseModel):
    """Represents a single medical concept extracted from text."""
    text: str = Field(..., description="The raw text span extracted from the note")
    category: str = Field(..., description="Category: SYMPTOM, DIAGNOSIS, TREATMENT, etc.")
    confidence: float = Field(default=1.0, description="NER extraction confidence")
    normalized_code: Optional[str] = Field(default=None, description="Standard code (e.g., UMLS CUI, HPO ID)")
    ontology: Optional[str] = Field(default=None, description="Source of code: UMLS, HPO, ORDO")

# =================================================================
# 2. Input Models (The Raw Clinical Data)
# =================================================================

class PatientDemographics(BaseModel):
    """Patient basic information."""
    patient_id: str
    age: int
    gender: str = Field(..., description="M, F, or Other")
    dob: Optional[date] = None

class ClinicalNote(BaseModel):
    """The raw clinical note as input by a doctor."""
    note_id: str
    patient: PatientDemographics
    date_of_visit: date
    raw_text: str = Field(..., description="Unstructured clinical text")
    specialty: str = Field(default="General Practice")

# =================================================================
# 3. Output Models (The Final Structured & Validated Record)
# =================================================================

class ValidationFlag(BaseModel):
    """Represents a detected contradiction or rule violation."""
    flag_type: str = Field(..., description="Type of error: DEMOGRAPHIC, TEMPORAL, CLINICAL")
    description: str = Field(..., description="Detailed explanation of the contradiction")
    severity: str = Field(default="WARNING", description="WARNING or CRITICAL")

class StructuredPatientRecord(BaseModel):
    """The final output of the pre-analysis module."""
    note_id: str
    patient: PatientDemographics
    extracted_symptoms: List[MedicalEntity] = []
    extracted_diagnoses: List[MedicalEntity] = []
    extracted_treatments: List[MedicalEntity] = []
    validation_flags: List[ValidationFlag] = []
    is_valid: bool = Field(default=True, description="False if critical contradictions are found")

