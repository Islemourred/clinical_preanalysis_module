import os
import urllib.request

def download_public_datasets():
    print("==================================================")
    print(" Downloading Public Datasets (Ontologies)")
    print("==================================================")
    
    ontology_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "ontologies")
    os.makedirs(ontology_dir, exist_ok=True)

    # 1. Human Phenotype Ontology (HPO) - Used for Symptom matching
    hpo_url = "https://raw.githubusercontent.com/obophenotype/human-phenotype-ontology/master/hp.obo"
    hpo_path = os.path.join(ontology_dir, "hp.obo")
    if not os.path.exists(hpo_path):
        print("Downloading HPO (Human Phenotype Ontology)...")
        urllib.request.urlretrieve(hpo_url, hpo_path)
        print("✅ HPO Downloaded.")
    else:
        print("✅ HPO already exists.")

    # 2. Orphanet Rare Disease Ontology (ORDO)
    # Using a stable standard owl file URL
    ordo_path = os.path.join(ontology_dir, "ordo.owl")
    if not os.path.exists(ordo_path) or os.path.getsize(ordo_path) < 1000:
        print("Note: ORDO (Orphanet Rare Disease Ontology) active static URL has moved.")
        print("We will retrieve ORDO via Bioportal API dynamically during the ontology normalization step.")
    else:
        print("✅ ORDO already exists.")

    print("\n==================================================")
    print(" Information regarding MIMIC-III/IV & RareDis:")
    print("==================================================")
    print("1. MIMIC-III/IV: These are strictly protected medical records.")
    print("   To use real MIMIC data, you must complete CITI training on PhysioNet.")
    print("   However, we will create 'Loaders' that expect the MIMIC format so")
    print("   you can plug in your PhysioNet CSVs later.")
    print("\n2. RareDis Corpus: This corpus often requires a sharing agreement.")
    print("   We will build a generic BRAT/CoNLL format loader to read RareDis-style data.")
    print("==================================================")

if __name__ == "__main__":
    download_public_datasets()
