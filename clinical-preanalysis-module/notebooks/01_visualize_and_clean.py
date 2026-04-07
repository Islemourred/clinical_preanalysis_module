import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.utils.text_cleaner import ClinicalTextCleaner

def run_eda_and_cleaning():
    print("==================================================")
    print(" PRO-LEVEL EDA & DATA CLEANING - CLINICAL PIPELINE")
    print("==================================================")

    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_path = os.path.join(base_dir, "data", "raw", "mock_clinical_notes.json")
    
    # 1. Load Data
    with open(data_path, "r", encoding="utf-8") as f:
        raw_notes = json.load(f)

    print(f"✅ Loaded {len(raw_notes)} raw clinical records.")

    # 2. Extract Data for Analysis
    df_data = []
    cleaner = ClinicalTextCleaner()

    for idx, note in enumerate(raw_notes):
        patient = note['patient']
        raw_text = note['raw_text']
        
        # Apply the Professional Cleaning Pipeline
        # To show the cleaner working, we inject artificial EMR noise into the raw_text dynamically 
        # just for this test, as our mock data is fairly clean.
        noisy_text = f"[_**{patient['gender']} Patient**_] \n\n ------------------- \n {raw_text}  \n   [**Date: 2026**]"
        cleaned_text = cleaner.clean_text(noisy_text)
        
        df_data.append({
            "note_id": note['note_id'],
            "age": patient['age'],
            "gender": patient['gender'],
            "specialty": note['specialty'],
            "raw_length": len(noisy_text),
            "cleaned_length": len(cleaned_text),
            "noise_removed_bytes": len(noisy_text) - len(cleaned_text),
            "cleaned_text": cleaned_text
        })

    df = pd.DataFrame(df_data)

    # 3. Print Statistical Overview
    print("\n[ DATA STATISTICS ]")
    print(df[['age', 'raw_length', 'cleaned_length', 'noise_removed_bytes']].describe().to_string())

    print("\n[ PRE-PROCESSING SUCCESS ]")
    print(f"Total noise characters mathematically stripped by cleaner: {df['noise_removed_bytes'].sum()} bytes")

    # 4. Generate Visualizations
    sns.set_theme(style="whitegrid", palette="muted")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot A: Patient Demographics Distribution
    sns.histplot(data=df, x="age", hue="gender", multiple="stack", bins=10, ax=axes[0])
    axes[0].set_title("Patient Age & Gender Distribution")
    axes[0].set_xlabel("Patient Age")
    axes[0].set_ylabel("Count")

    # Plot B: Text Length Reduction (Raw vs Cleaned)
    val_raw = df['raw_length'].mean()
    val_clean = df['cleaned_length'].mean()
    sns.barplot(x=["Raw (Noisy) EMR Text", "Cleaned BERT-Ready Text"], y=[val_raw, val_clean], ax=axes[1], palette="Blues_d")
    axes[1].set_title("Average Characters per Note (Data Noise Reduction)")
    axes[1].set_ylabel("Average Character Length")

    # Save visualization physically
    plot_path = os.path.join(base_dir, "notebooks", "eda_visualization.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    print(f"\n📈 Visual Graph Generated and Saved to: {plot_path}")

    # 5. Display Before/After for the First Note
    print("\n--- Example: Before & After Cleaning ---")
    print("🔴 RAW EMR TEXT (Simulated MIMIC style):")
    simulated_raw = f"[_**{raw_notes[0]['patient']['gender']} Patient**_] \n\n ------------------- \n {raw_notes[0]['raw_text']}  \n   [**Date: 2026**]"
    print(simulated_raw)
    
    print("\n🟢 CLEANED & NORMALIZED TEXT (Ready for ClinicalBERT):")
    print(df.iloc[0]['cleaned_text'])
    print("------------------------------------------")

if __name__ == "__main__":
    run_eda_and_cleaning()
