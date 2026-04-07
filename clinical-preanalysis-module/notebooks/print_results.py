import json

with open("data/processed/pipeline_results.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print("=" * 70)
print("  PIPELINE RESULTS SUMMARY")
print("=" * 70)

for r in data:
    nid = r["note_id"]
    valid = r["is_valid"]
    ns = len(r["extracted_symptoms"])
    nd = len(r["extracted_diagnoses"])
    nt = len(r["extracted_treatments"])
    nf = len(r["validation_flags"])  
    status = "[OK] VALID" if valid else "[X] INVALID"
    print(f"  {nid}: {status} | symptoms={ns}, diagnoses={nd}, treatments={nt}, flags={nf}")
    
    for flag in r["validation_flags"]:
        print(f"    -> [{flag['severity']}] {flag['flag_type']}: {flag['description']}")

total = len(data)
valid_count = sum(1 for r in data if r["is_valid"])
invalid_count = total - valid_count
total_flags = sum(len(r["validation_flags"]) for r in data)
critical = sum(1 for r in data for f in r["validation_flags"] if f["severity"] == "CRITICAL")

print(f"\n  TOTALS: {total} notes | {valid_count} valid | {invalid_count} invalid | {total_flags} flags | {critical} CRITICAL")
