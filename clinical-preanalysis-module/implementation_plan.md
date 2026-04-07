# Detailed Implementation Plan: Clinical Pre-analysis Module

Based on your State of the Art document, your module is a **hybrid system** that takes raw clinical text, extracts entities using deep learning, normalizes them via ontologies, and runs rule-based checks for contradictions. 

Here is the step-by-step roadmap we will follow to build this module from scratch:

---

## Phase 1: Data Preparation & Foundation
Since datasets like MIMIC-IV and RareDis restrict immediate public access, we must build robust data handlers first.
* **Step 1.1: Data Models:** Create `pydantic` schemas for our inputs (Raw Clinical Note) and outputs (Structured Patient Record).
* **Step 1.2: Mock Data Generator:** Create a utility to generate realistic "dummy" clinical notes specifically targeting rare disease profiles (e.g., Cystic Fibrosis, Ehlers-Danlos syndrome) to test our pipeline.

## Phase 2: Semantic Entity Extraction (The Deep Learning Component)
We will implement the NLP layer responsible for reading the text and identifying medical entities.
* **Step 2.1: ClinicalBERT Setup:** Create a wrapper around HuggingFace's `transformers` library to load a pre-trained ClinicalBERT / PubMedBERT model.
* **Step 2.2: NER Pipeline:** Build a pipeline to extract specific entities such as **Symptoms/Phenotypes**, **Diagnoses**, **Treatments**, and **Patient History**.

## Phase 3: Ontology Normalization 
Once we have raw text entities (e.g., "fast heart rate"), we must translate them into standard medical codes.
* **Step 3.1: HPO (Human Phenotype Ontology) Linker:** Write a module using `pronto` to map extracted symptoms to HPO terms (crucial for rare diseases).
* **Step 3.2: ORDO/UMLS Linker:** Map identified diseases to Orphanet (ORDO) or UMLS identifiers.
* **Step 3.3: Fuzzy Matching:** Implement a fuzzy-string/semantic matching algorithm to handle slight variations in how doctors write symptoms.

## Phase 4: Inconsistency & Contradiction Detection (Your Core Contribution)
This is the rule-based system that validates the extracted data to ensure high accuracy.
* **Step 4.1: Demographic Rules:** Flag impossible scenarios (e.g., "Ovarian Cyst" in a male patient).
* **Step 4.2: Temporal/Chronological Rules:** Detect illogical timelines (e.g., "Date of surgery before Date of birth").
* **Step 4.3: Clinical/Phenotype Rules:** Flag contradictions in symptoms based on ontology relationships (e.g., extracting both "Hyperglycemia" and "Hypoglycemia" simultaneously).

## Phase 5: Pipeline Integration & Orchestration
* **Step 5.1: The Hybrid Controller:** Create the main `Pipeline` class that sequentially chains Phase 2 (ClinicalBERT), Phase 3 (Ontology), and Phase 4 (Rules).
* **Step 5.2: Structured JSON Output:** Format the final output so it easily feeds into a future Diagnostic or UI system.

## Phase 6: API Interface
* **Step 6.1: FastAPI Server:** Wrap the pipeline in a `FastAPI` instance. Provide an endpoint (e.g., `POST /analyze`) where a user can send clinical text and receive the structured, validated JSON back.

## Phase 7: Evaluation
* **Step 7.1: Metrics Setup:** Implement a testing script to measure precision, recall, and F1-score for the NER extraction, and accuracy for the inconsistency detection module.

---
