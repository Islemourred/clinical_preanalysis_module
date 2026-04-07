import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from datetime import date
from loguru import logger

from src.pipeline.hybrid_pipeline import HybridPipeline
from src.structuring.models import ClinicalNote, PatientDemographics, StructuredPatientRecord

# ============================================================
# Phase 6: REST API Interface for the Clinical Pre-Analysis Module
# ============================================================

app = FastAPI(
    title="Clinical Pre-Analysis Module API",
    description=(
        "A hybrid module combining ClinicalBERT (Deep Learning) + "
        "Rule-Based Validation + Ontology Normalization (HPO/ORDO) "
        "for rare disease diagnosis support."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance (lazy-loaded on first request)
pipeline: Optional[HybridPipeline] = None


def get_pipeline() -> HybridPipeline:
    global pipeline
    if pipeline is None:
        logger.info("First request — initializing pipeline...")
        pipeline = HybridPipeline()
    return pipeline


# --- Request/Response Models ---

class AnalyzeRequest(BaseModel):
    """API request body."""
    note_id: str = "API_NOTE_001"
    patient_id: str = "P_API_001"
    age: int = 30
    gender: str = "F"
    dob: Optional[str] = None
    date_of_visit: str = str(date.today())
    raw_text: str
    specialty: str = "General Practice"

    class Config:
        json_schema_extra = {
            "example": {
                "note_id": "NOTE_EDS_001",
                "patient_id": "P_2001",
                "age": 25,
                "gender": "F",
                "date_of_visit": "2026-04-07",
                "raw_text": "Patient presents with severe joint hypermobility, chronic pain, and highly elastic skin. Suspected Ehlers-Danlos Syndrome.",
                "specialty": "Genetics"
            }
        }


# --- Endpoints ---

@app.get("/")
def root():
    return {
        "module": "Clinical Pre-Analysis Module for Rare Disease Diagnosis",
        "version": "1.0.0",
        "architecture": "Hybrid: ClinicalBERT + Rule-Based + Ontology (HPO/ORDO)",
        "endpoints": {
            "POST /analyze": "Analyze a single clinical note",
            "GET /health": "Check if the pipeline is ready",
        }
    }


@app.get("/health")
def health_check():
    return {"status": "healthy", "pipeline_loaded": pipeline is not None}


@app.post("/analyze", response_model=StructuredPatientRecord)
def analyze_note(request: AnalyzeRequest):
    """
    Analyze a clinical note through the full hybrid pipeline.
    
    Returns a structured patient record with:
    - Extracted symptoms, diagnoses, treatments (via ClinicalBERT)
    - Normalized ontology codes (HPO, ORDO)
    - Validation flags for detected inconsistencies
    """
    try:
        pipe = get_pipeline()

        # Build ClinicalNote from request
        dob_parsed = None
        if request.dob:
            dob_parsed = date.fromisoformat(request.dob)

        note = ClinicalNote(
            note_id=request.note_id,
            patient=PatientDemographics(
                patient_id=request.patient_id,
                age=request.age,
                gender=request.gender,
                dob=dob_parsed
            ),
            date_of_visit=date.fromisoformat(request.date_of_visit),
            raw_text=request.raw_text,
            specialty=request.specialty
        )

        result = pipe.analyze(note)
        return result

    except Exception as e:
        logger.error(f"Error analyzing note: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
