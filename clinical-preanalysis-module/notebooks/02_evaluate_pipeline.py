"""
Phase 7: Full Pipeline Evaluation Script.

Runs the entire hybrid pipeline on all mock clinical notes and generates:
1. Detailed per-note analysis report
2. Aggregated metrics (entity counts, contradiction detection accuracy)
3. Professional visualizations for the jury presentation
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import pandas as pd
from datetime import date
from loguru import logger

from src.pipeline.hybrid_pipeline import HybridPipeline
from src.structuring.models import ClinicalNote, PatientDemographics


def load_mock_notes():
    """Load mock clinical notes from JSON."""
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                             "data", "raw", "mock_clinical_notes.json")
    with open(data_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    
    notes = []
    for item in raw:
        p = item["patient"]
        dob = None
        if p.get("dob"):
            dob = date.fromisoformat(p["dob"])
        
        note = ClinicalNote(
            note_id=item["note_id"],
            patient=PatientDemographics(
                patient_id=p["patient_id"],
                age=p["age"],
                gender=p["gender"],
                dob=dob
            ),
            date_of_visit=date.fromisoformat(item["date_of_visit"]),
            raw_text=item["raw_text"],
            specialty=item["specialty"]
        )
        notes.append(note)
    return notes


def run_evaluation():
    print("=" * 70)
    print("  FULL PIPELINE EVALUATION - Clinical Pre-Analysis Module")
    print("  Hybrid Architecture: ClinicalBERT + Rules + Ontologies")
    print("=" * 70)

    # 1. Initialize pipeline
    pipeline = HybridPipeline()

    # 2. Load all mock notes
    notes = load_mock_notes()
    print(f"\nLoaded {len(notes)} clinical notes for evaluation.\n")

    # 3. Run pipeline on all notes
    results = pipeline.analyze_batch(notes)

    # 4. Export structured results
    output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "processed")
    output_path = os.path.join(output_dir, "pipeline_results.json")
    pipeline.export_results(results, output_path)

    # 5. Detailed Report
    print("\n" + "=" * 70)
    print("  DETAILED RESULTS PER NOTE")
    print("=" * 70)

    report_data = []
    for record in results:
        status = "[X] INVALID" if not record.is_valid else "[OK] VALID"
        n_symptoms = len(record.extracted_symptoms)
        n_diagnoses = len(record.extracted_diagnoses)
        n_treatments = len(record.extracted_treatments)
        n_flags = len(record.validation_flags)
        n_critical = sum(1 for f in record.validation_flags if f.severity == "CRITICAL")

        print(f"\n[NOTE] {record.note_id} ({record.patient.gender}, Age {record.patient.age}) -- {status}")
        print(f"   Symptoms: {n_symptoms} | Diagnoses: {n_diagnoses} | Treatments: {n_treatments}")
        
        if record.extracted_symptoms:
            for s in record.extracted_symptoms:
                code = f" -> {s.ontology}:{s.normalized_code}" if s.normalized_code else ""
                print(f"     [SYMPTOM] \"{s.text}\"{code}")
        
        if record.extracted_diagnoses:
            for d in record.extracted_diagnoses:
                code = f" -> {d.ontology}:{d.normalized_code}" if d.normalized_code else ""
                print(f"     [DIAGNOSIS] \"{d.text}\"{code}")

        if record.extracted_treatments:
            for t in record.extracted_treatments:
                print(f"     [TREATMENT] \"{t.text}\"")

        if record.validation_flags:
            print(f"   FLAGS ({n_flags}):")
            for flag in record.validation_flags:
                icon = "[CRITICAL]" if flag.severity == "CRITICAL" else "[WARNING]"
                print(f"     {icon} [{flag.flag_type}] {flag.description}")

        report_data.append({
            "note_id": record.note_id,
            "age": record.patient.age,
            "gender": record.patient.gender,
            "symptoms": n_symptoms,
            "diagnoses": n_diagnoses,
            "treatments": n_treatments,
            "flags": n_flags,
            "critical_flags": n_critical,
            "is_valid": record.is_valid
        })

    # 6. Aggregated Metrics
    df = pd.DataFrame(report_data)
    
    print("\n" + "=" * 70)
    print("  AGGREGATED METRICS")
    print("=" * 70)
    total = len(df)
    valid = df["is_valid"].sum()
    invalid = total - valid
    total_entities = df["symptoms"].sum() + df["diagnoses"].sum() + df["treatments"].sum()
    total_flags = df["flags"].sum()
    total_critical = df["critical_flags"].sum()

    print(f"  Total Notes Analyzed:     {total}")
    print(f"  Valid Records:            {valid} ({valid/total*100:.0f}%)")
    print(f"  Invalid Records:          {invalid} ({invalid/total*100:.0f}%)")
    print(f"  Total Entities Extracted: {total_entities}")
    print(f"  Total Flags Raised:       {total_flags}")
    print(f"  Critical Contradictions:  {total_critical}")

    # Expected contradictions in our mock data:
    # NOTE_003: Demographic (male + ovarian cyst) = 1 CRITICAL
    # NOTE_004: Clinical (hyperglycemia + hypoglycemia) = 1 CRITICAL
    # NOTE_005: Temporal (surgery in 2018, born 2021) = 1 CRITICAL
    expected_contradictions = 3
    detected = total_critical
    detection_rate = (min(detected, expected_contradictions) / expected_contradictions * 100) if expected_contradictions > 0 else 0

    print(f"\n  --- Contradiction Detection Performance ---")
    print(f"  Expected contradictions in test data: {expected_contradictions}")
    print(f"  Detected contradictions:              {detected}")
    print(f"  Detection Rate:                       {detection_rate:.0f}%")

    # 7. Generate Visualizations
    sns.set_theme(style="whitegrid", palette="Set2")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Clinical Pre-Analysis Module — Evaluation Dashboard", fontsize=16, fontweight="bold")

    # Plot A: Entity Extraction Distribution
    entity_df = df[["note_id", "symptoms", "diagnoses", "treatments"]].melt(
        id_vars="note_id", var_name="Entity Type", value_name="Count"
    )
    sns.barplot(data=entity_df, x="note_id", y="Count", hue="Entity Type", ax=axes[0, 0])
    axes[0, 0].set_title("Extracted Entities per Note")
    axes[0, 0].tick_params(axis='x', rotation=45)

    # Plot B: Valid vs Invalid Records
    validity_counts = df["is_valid"].value_counts()
    labels = ["Valid" if v else "Invalid" for v in validity_counts.index]
    colors = ["#2ecc71" if v else "#e74c3c" for v in validity_counts.index]
    axes[0, 1].pie(validity_counts, labels=labels, colors=colors, autopct="%1.0f%%",
                    startangle=90, textprops={"fontsize": 12})
    axes[0, 1].set_title("Record Validity Distribution")

    # Plot C: Flags by Type
    flag_types = {"DEMOGRAPHIC": 0, "TEMPORAL": 0, "CLINICAL": 0}
    for record in results:
        for flag in record.validation_flags:
            if flag.flag_type in flag_types:
                flag_types[flag.flag_type] += 1
    sns.barplot(x=list(flag_types.keys()), y=list(flag_types.values()), ax=axes[1, 0], palette="Reds_d")
    axes[1, 0].set_title("Contradiction Flags by Category")
    axes[1, 0].set_ylabel("Count")

    # Plot D: Contradiction Detection Rate
    categories = ["Expected", "Detected"]
    values = [expected_contradictions, detected]
    bars = axes[1, 1].bar(categories, values, color=["#3498db", "#e67e22"])
    axes[1, 1].set_title("Contradiction Detection Performance")
    axes[1, 1].set_ylabel("Count")
    for bar, val in zip(bars, values):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        str(val), ha="center", fontweight="bold")

    plt.tight_layout()
    plot_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                             "notebooks", "evaluation_dashboard.png")
    plt.savefig(plot_path, dpi=300)
    print(f"\n[CHART] Evaluation Dashboard saved to: {plot_path}")
    print("=" * 70)


if __name__ == "__main__":
    run_evaluation()
