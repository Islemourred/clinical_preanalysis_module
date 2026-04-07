# Chapitre 2 : État de l'Art

## 2.1 Introduction

Le diagnostic des maladies rares constitue l'un des défis les plus complexes de la médecine moderne. Avec plus de 7 000 maladies rares identifiées affectant collectivement plus de 400 millions de personnes dans le monde (Rei et al., 2024), ces pathologies se caractérisent par leur faible prévalence individuelle, leur hétérogénéité clinique et le manque chronique de données annotées. Le délai diagnostique moyen, souvent appelé « odyssée diagnostique », peut atteindre plusieurs années, engendrant des conséquences significatives sur la prise en charge thérapeutique et la qualité de vie des patients (Schaefer et al., 2020).

Dans ce contexte, l'intelligence artificielle (IA) et le traitement automatique du langage naturel (TALN) offrent des perspectives prometteuses pour automatiser l'extraction, la structuration et l'analyse des données cliniques textuelles. Les dossiers médicaux électroniques (DME), les comptes rendus cliniques et la littérature scientifique contiennent une quantité considérable d'informations non structurées — symptômes, antécédents médicaux, traitements, résultats d'examens — dont l'exploitation manuelle demeure coûteuse, chronophage et sujette aux erreurs.

Le projet qui fait l'objet de ce mémoire vise à concevoir un **module de pré-analyse clinique hybride**, combinant des modèles de langage pré-entraînés sur des corpus cliniques (notamment ClinicalBERT) et des méthodes à base de règles, afin de préparer et structurer les données cliniques en amont de la phase diagnostique. Ce module s'inscrit dans une chaîne de traitement destinée à assister le diagnostic des maladies rares, en extrayant les entités médicales pertinentes, en normalisant les données selon des ontologies standardisées et en détectant les incohérences dans les dossiers patients.

Ce chapitre présente un état de l'art détaillé et analytique des travaux existants, organisé selon cinq axes principaux : (1) les approches de traitement automatique du langage naturel clinique, (2) les méthodes d'aide au diagnostic des maladies rares, (3) les ontologies et bases de connaissances biomédicales, (4) les jeux de données et corpus cliniques, et (5) les approches hybrides combinant apprentissage profond et systèmes à base de règles.

---

## 2.2 Traitement Automatique du Langage Naturel Clinique

### 2.2.1 Modèles de langage pré-entraînés pour le domaine biomédical

L'émergence des modèles de langage pré-entraînés basés sur l'architecture Transformer (Vaswani et al., 2017) a profondément transformé le domaine du TALN biomédical. Le modèle BERT (*Bidirectional Encoder Representations from Transformers*) (Devlin et al., 2019), en particulier, a établi de nouveaux standards de performance sur de nombreuses tâches de compréhension du langage naturel grâce à son mécanisme d'attention bidirectionnelle.

Plusieurs variantes spécialisées ont été développées pour le domaine biomédical et clinique :

- **BioBERT** (Lee et al., 2020) : pré-entraîné sur des corpus de littérature biomédicale (PubMed et PMC), ce modèle a démontré des améliorations significatives sur les tâches de reconnaissance d'entités nommées (NER), d'extraction de relations et de réponse aux questions biomédicales par rapport au BERT généraliste.

- **PubMedBERT** (Gu et al., 2022) : contrairement à BioBERT qui initialise ses poids à partir de BERT général, PubMedBERT est pré-entraîné *from scratch* exclusivement sur des textes biomédicaux. Li et al. (2025) ont montré que PubMedBERT atteint les meilleures performances pour l'extraction d'entités médicales, surpassant BERT, BioBERT et ClinicalBERT sur des tâches de NER biomédical, en particulier lorsqu'il est combiné avec une approche par *span* pour l'identification des frontières d'entités.

- **ClinicalBERT** (Huang et al., 2019) : ce modèle constitue une contribution majeure pour le TALN clinique. Alsentzer et al. (2019) ont publié des *embeddings* ClinicalBERT en accès libre, entraînés sur les notes cliniques de la base MIMIC-III. Leurs expériences démontrent que les modèles spécialisés sur le domaine clinique améliorent les performances sur les tâches de NER clinique et d'inférence en langage médical naturel (MedNLI) par rapport aux modèles généraux ou biomédicaux. Cependant, les auteurs soulignent une limitation notable : ces modèles montrent des performances dégradées sur la tâche de désidentification des données, en raison de différences dans la distribution des données entre le corpus d'entraînement et les données cibles.

- **BlueBERT** (Peng et al., 2019) : combinant un pré-entraînement sur PubMed et MIMIC-III, ce modèle a été évalué sur plusieurs benchmarks biomédicaux, démontrant l'importance du domaine de pré-entraînement pour les performances en aval.

L'étude comparative de Kim et al. (2021) sur l'extraction d'informations d'essais cliniques (CT-BERT) a systématiquement évalué ces différents modèles — BERT, BioBERT, ClinicalBERT et BlueBERT — sur des tâches de NER appliquées aux essais cliniques. Les résultats montrent que BioBERT fine-tuné sur des données d'essais cliniques obtient les meilleures performances pour la NER, tandis qu'un modèle hybride combinant des règles et de l'apprentissage automatique s'avère le plus efficace pour l'extraction de relations, surpassant les approches purement neuronales et les systèmes existants comme Criteria2Query (Yuan et al., 2019).

### 2.2.2 Reconnaissance d'entités nommées (NER) en contexte clinique

La reconnaissance d'entités nommées constitue une étape fondamentale dans la chaîne de traitement du TALN clinique. Elle vise à identifier et classifier automatiquement les entités médicales — diagnostics, symptômes, médicaments, procédures, localisations anatomiques — dans les textes cliniques non structurés.

**Approches basées sur les modèles pré-entraînés.** L'étude de Li et al. (2025) propose une analyse comparative approfondie des modèles de langage pré-entraînés basés sur les Transformers (BERT, BioBERT, PubMedBERT, ClinicalBERT) pour l'extraction d'entités médicales. Cette étude explore également l'apprentissage à partir de peu d'exemples (*Few-shot Learning*), validant son efficacité dans les scénarios à faibles ressources, avec des améliorations significatives des performances obtenues avec aussi peu que 10 exemples d'entraînement. L'approche par *span* (*Span-based approach*) se révèle supérieure pour l'identification des frontières d'entités par rapport aux approches séquentielles traditionnelles de type BIO.

**Intégration de graphes de connaissances.** Xu et al. (2025) proposent une méthode innovante de NER pour les dossiers médicaux électroniques chinois intégrant ClinicalBERT avec un graphe de connaissances médical. Le modèle CBT-KG (*ClinicalBERT with Knowledge Graph*) combine les représentations contextuelles de ClinicalBERT avec des embeddings d'entités obtenues via TransE (*Translating Embeddings*), le tout fusionné avec des caractéristiques multi-niveaux au niveau du caractère (position, catégorie contextuelle, embeddings sémantiques). L'architecture finale emploie une couche BiLSTM suivie d'un CRF (*Conditional Random Field*) pour la prédiction des étiquettes. Ce modèle atteint un score F1 de 89,44 % sur des jeux de données publics, surpassant plusieurs modèles de base existants. Cette approche illustre l'intérêt de combiner des modèles de langage spécialisés avec des connaissances structurées externes pour améliorer la NER dans le domaine médical.

**NER pour les critères d'éligibilité aux essais cliniques.** Sun et Tao (2023) présentent un pipeline d'extraction d'informations spécifiquement conçu pour les critères d'éligibilité des essais cliniques sur la maladie d'Alzheimer. Ce pipeline combine le prétraitement des données avec l'outil CLAMP, un modèle NER basé sur les CRF capable d'identifier sept types d'entités (Problem, Medication, Lab, Rating Criteria, Social Determinant Health, Procedure, Fertilize), et un composant de normalisation d'entités (NEN) utilisant SapBERT avec des stratégies de correspondance exacte et partielle, ainsi que des règles personnalisées pour gérer les entités à préfixes négatifs. Le modèle NER atteint un F1 micro-moyen de 0,816, tandis que le composant NEN atteint une précision de 0,940 pour les entités normalisées.

### 2.2.3 Structuration et normalisation des textes cliniques

La structuration des textes cliniques — c'est-à-dire la transformation de données textuelles non structurées en représentations structurées et standardisées — constitue un enjeu central pour l'exploitation automatisée des données médicales.

Borisova et al. (2021) proposent une méthode hybride pour la transformation de textes cliniques en format structuré, appliquée au contexte médical bulgare. Leur approche utilise MBG-ClinicalBERT, un modèle ClinicalBERT fine-tuné sur des textes médicaux en langue bulgare, pour l'encodage des diagnostics, combiné avec un système à base de règles et de recherche par similarité pour l'extraction des symptômes. Cette étude met en lumière plusieurs défis majeurs : l'adaptation des outils TALN aux langues à faibles ressources, les limitations en termes de précision de la NER, et la complexité du *entity linking* entre les entités extraites et les terminologies médicales standardisées.

La normalisation des entités (*Named Entity Normalization* — NEN) demeure un défi technique important. Les travaux de Sun et Tao (2023) montrent que les modèles de deep learning comme SapBERT, pré-entraîné sur les synonymes de l'UMLS, atteignent des performances élevées mais peinent encore à normaliser correctement les entités avec des préfixes négatifs et les abréviations cliniques. L'intégration de règles personnalisées permet de compenser partiellement ces limitations.

### 2.2.4 Raisonnement numérique dans les textes cliniques

Au-delà de l'extraction textuelle, certains phénotypes nécessitent une interprétation numérique pour être correctement identifiés. Mandal et al. (2022) proposent une méthodologie non supervisée pour le raisonnement numérique dans les textes cliniques, exploitant les embeddings ClinicalBERT et des connaissances externes pour l'extraction de phénotypes. Par exemple, une température de 102°F doit être interprétée comme correspondant au phénotype « fièvre ». Cette approche montre des améliorations significatives par rapport aux méthodes non supervisées et supervisées existantes, démontrant le potentiel d'une extraction précise des phénotypes sans nécessiter d'annotation manuelle. Cette dimension est particulièrement pertinente dans le contexte des maladies rares, où les phénotypes sont souvent décrits en termes de valeurs numériques dans les notes cliniques.

---

## 2.3 Aide au Diagnostic des Maladies Rares

### 2.3.1 Panorama des systèmes d'aide au diagnostic

Schaefer et al. (2020) présentent une revue de portée (*scoping review*) analysant 68 études sur les systèmes d'aide au diagnostic des maladies rares. Cette revue systématique catégorise les approches selon trois dimensions :

1. **Le matériel de données** : concepts phénotypiques, images médicales, fluides biologiques.
2. **La méthodologie** : approches fondées sur les connaissances (*knowledge-based*), approches guidées par les données (*data-driven*), et approches hybrides.
3. **Les processus d'évaluation** : diversité des métriques et des protocoles de validation.

Les principaux constats de cette revue sont les suivants : la majorité des systèmes se concentrent sur les concepts phénotypiques comme matériel d'entrée ; les approches hybrides, combinant raisonnement par règles et apprentissage automatique, émergent comme une tendance prometteuse ; et un besoin critique de standardisation des méthodes de validation, de reproductibilité et d'explicabilité des outils diagnostiques est identifié. Les auteurs soulignent également que de nombreux systèmes visent un support diagnostique généraliste pour les maladies rares, plutôt que des solutions ciblant des pathologies spécifiques.

### 2.3.2 Identification des maladies rares dans les notes cliniques

**Approche ontologique avec supervision faible.** Dong et al. (2021, 2023) présentent un cadre méthodologique innovant pour l'identification des maladies rares à partir des notes cliniques, fondé sur les ontologies et la supervision faible (*weak supervision*). Leur approche se décompose en deux étapes principales :

- **Liaison Texte-UMLS** : utilisation d'un outil NER+L (SemEHR) pour identifier les mentions d'entités cliniques et les lier aux concepts de l'UMLS (*Unified Medical Language System*).
- **Correspondance UMLS-ORDO** : mise en correspondance des concepts UMLS avec l'ontologie ORDO (*Orphanet Rare Disease Ontology*) pour identifier les maladies rares.

L'innovation principale réside dans l'utilisation de la supervision faible, employant des règles basées sur la longueur des mentions et la prévalence des maladies, pour améliorer la précision du *entity linking* sans nécessiter d'annotations expertes. Les résultats montrent des améliorations significatives de la précision et une cohérence des résultats entre différents jeux de données cliniques et institutions. Cette approche est particulièrement pertinente pour les maladies rares, où les données annotées sont extrêmement limitées.

**Classification de textes sur les maladies rares.** Rei et al. (2024) développent un classificateur automatique capable de distinguer les articles scientifiques et les articles de presse portant sur des maladies rares versus des maladies non rares. Leur méthodologie repose sur l'extraction de 709 termes MeSH relatifs aux maladies rares à partir des ontologies Mondo et MeSH, combinée avec un modèle RoBERTa fine-tuné pour la classification. Le classificateur atteint un score F1 de 85 % sur les résumés PubMed et de 71 % sur les articles de presse, illustrant le potentiel de l'intégration de l'IA et des ontologies pour la catégorisation automatique des maladies, tout en soulignant les défis liés à l'hétérogénéité des données entre domaines (littérature scientifique vs. presse).

### 2.3.3 Interprétation génomique assistée par l'IA

Dans le domaine du diagnostic génétique des maladies rares, De La Vega et al. (2021) présentent Fabric GEM (*Genomic Expert Module*), un système de support à la décision clinique basé sur l'IA. Ce système utilise des méthodes bayésiennes pour agréger les résultats de multiples algorithmes de prioritisation de variants avec des annotations de bases de données génomiques et cliniques. GEM a classé plus de 90 % des gènes causaux parmi les deux premiers candidats dans une cohorte rétrospective de 119 probands, en utilisant des descriptions phénotypiques manuelles ou dérivées par TALN clinique. Les résultats démontrent que le phénotypage profond par TALN clinique, combiné à l'IA, permet une automatisation substantielle du diagnostic génétique, réduisant potentiellement les coûts et accélérant la revue des cas. Cette étude met en évidence le rôle essentiel du TALN comme composant intégré dans les systèmes diagnostiques, au-delà de la simple extraction d'information.

### 2.3.4 Exploitation de la littérature scientifique par l'IA générative

Weng et al. (2025) introduisent l'*Evidence Aggregator* (EvAgg), un outil d'IA générative pour le diagnostic des maladies rares qui extrait systématiquement les informations pertinentes de la littérature scientifique. EvAgg emploie un pipeline à trois modules : sélection des articles, identification des observations et extraction du contenu. Les études utilisateur montrent une réduction de 34 % du temps de revue par rapport à la revue manuelle, avec des performances solides en termes de rappel et de précision. Cet outil illustre le potentiel de l'IA générative pour la curation de la littérature et l'aide au diagnostic, en réduisant considérablement la charge de travail des cliniciens.

### 2.3.5 Approches basées sur les grands modèles de langage (LLMs)

**Prompting ensembliste.** Chen et al. (2023) introduisent le *Models-Vote Prompting* (MVP), une approche de prompting ensembliste pour les LLMs dans un cadre d'apprentissage à partir de peu d'exemples (*Few-Shot Learning*), appliquée à l'identification des maladies rares. MVP combine les sorties de multiples LLMs par vote majoritaire pour améliorer les performances. Les auteurs présentent également un nouveau jeu de données de maladies rares dérivé de MIMIC-IV et proposent des *prompts* augmentés en format JSON pour l'évaluation automatisée des LLMs. Cette approche démontre que la combinaison de multiples modèles peut rivaliser avec les méthodes de prompting par auto-cohérence (*Self-Consistency*), tout en étant plus robuste.

**RAG spécialisé pour les maladies rares.** Williams et al. (2024) introduisent Zebra-Llama, un LLM contextuellement adapté au syndrome d'Ehlers-Danlos (SED) utilisant la génération augmentée par récupération (*Retrieval-Augmented Generation* — RAG). Ce modèle est fine-tuné avec des données collectées à partir de sources diversifiées (littérature scientifique, forums de patients) et transformées en format QCA (*Question-Context-Answer*). Zebra-Llama démontre des améliorations en termes d'exhaustivité, de précision, de clarté et de fiabilité des citations par rapport aux modèles de base. Cette approche illustre le potentiel des LLMs spécialisés pour la gestion de l'information sur les maladies rares, tout en soulignant l'importance des contributions en accès libre pour la communauté de recherche.

---

## 2.4 Ontologies et Bases de Connaissances Biomédicales

L'exploitation des ontologies et des bases de connaissances structurées constitue un pilier fondamental des systèmes d'aide au diagnostic des maladies rares. Ces ressources fournissent un cadre terminologique standardisé, des relations sémantiques entre les concepts médicaux et une interopérabilité entre les systèmes informatiques.

### 2.4.1 Ontologies des maladies rares

- **ORDO** (*Orphanet Rare Disease Ontology*) : maintenue par Orphanet, cette ontologie est spécifiquement dédiée aux maladies rares. Elle fournit une nomenclature standardisée, des classifications par systèmes physiologiques et des liens vers d'autres terminologies (UMLS, OMIM, MeSH). Les travaux de Dong et al. (2021, 2023) démontrent son utilité cruciale pour la mise en correspondance des concepts cliniques avec les maladies rares dans les systèmes d'extraction d'information.

- **MONDO** (*Monarch Disease Ontology*) : ontologie unificatrice construite de manière semi-automatique, intégrant des informations de multiples sources (OMIM, ORDO, GARD). Rei et al. (2024) utilisent MONDO comme source principale pour identifier les termes MeSH liés aux maladies rares en raison de sa propriété « rare » attribuée directement aux maladies, ce qui la distingue d'autres ontologies qui pourraient inclure des concepts plus larges (gènes, protéines) potentiellement liés.

### 2.4.2 Systèmes terminologiques et ontologiques généraux

- **UMLS** (*Unified Medical Language System*) : système terminologique intégrateur développé par la NLM, regroupant plus de 200 vocabulaires biomédicaux. L'UMLS joue un rôle central dans les systèmes de TALN clinique en fournissant les *Concept Unique Identifiers* (CUI) pour la normalisation des entités et les relations sémantiques pour le raisonnement. Les travaux de Sun et Tao (2023) et de Dong et al. (2021) démontrent son rôle essentiel comme pivot terminologique dans les pipelines de normalisation.

- **HPO** (*Human Phenotype Ontology*) : ontologie dédiée à la description standardisée des anomalies phénotypiques, utilisée notamment par les systèmes de prioritisation de variants génétiques comme Fabric GEM (De La Vega et al., 2021) et les outils de phénotypage profond. L'HPO permet une représentation structurée des phénotypes patients, facilitant la corrélation phénotype-génotype.

- **MeSH** (*Medical Subject Headings*) : vocabulaire contrôlé maintenu par la NLM pour l'indexation des articles biomédicaux. Rei et al. (2024) soulignent que, bien que complet, le MeSH ne possède pas de classification parfaite des maladies rares — le terme « Rare Diseases » (D035583) n'est ni parent de toutes les maladies rares ni systématiquement utilisé dans l'indexation — ce qui nécessite le recours à des ontologies complémentaires comme Mondo ou ORDO.

- **SNOMED CT** : terminologie clinique comprehensive utilisée dans les systèmes de DME pour le codage structuré des informations cliniques.

### 2.4.3 Graphes de connaissances médicaux

L'intégration de graphes de connaissances dans les systèmes de TALN clinique représente une tendance émergente. Xu et al. (2025) construisent un graphe de connaissances médical comprenant 28 765 entités et 63 182 relations, couvrant sept types d'entités (Check, Department, Disease, Drug, Food, Producer, Symptom) et plusieurs types de relations sémantiques (belongs_to, common_drug, has_symptom, etc.). L'intégration de ces connaissances structurées via des embeddings TransE dans un modèle de NER basé sur ClinicalBERT améliore significativement les performances, démontrant la complémentarité entre les représentations contextuelles des modèles de langage et les connaissances structurées des graphes.

---

## 2.5 Jeux de Données et Corpus Cliniques

La disponibilité de jeux de données annotés et de corpus cliniques constitue un facteur déterminant pour le développement et l'évaluation des systèmes de TALN clinique, en particulier dans le domaine des maladies rares où les données sont intrinsèquement rares.

### 2.5.1 Corpus cliniques à grande échelle

- **MIMIC-III/IV** (*Medical Information Mart for Intensive Care*) : base de données cliniques accessible publiquement, contenant les dossiers de plus de 40 000 patients admis dans les unités de soins intensifs du Beth Israel Deaconess Medical Center. MIMIC-III est utilisée comme corpus d'entraînement pour le pré-entraînement de ClinicalBERT (Alsentzer et al., 2019 ; Huang et al., 2019) et comme source de données pour les études sur les maladies rares. Chen et al. (2023) ont dérivé un nouveau jeu de données de maladies rares à partir de MIMIC-IV, démontrant l'utilité de ces corpus pour des applications au-delà de leur objectif initial en soins intensifs.

### 2.5.2 Corpus spécialisés pour les maladies rares

- **RareDis Corpus** (Martínez-deMiguel et al., 2021) : corpus manuellement annoté spécifiquement conçu pour la recherche sur les maladies rares. Construit à partir de résumés d'articles scientifiques, il fournit des annotations d'entités et de relations avec un accord inter-annotateurs élevé (F1 de 83,5 % pour les entités et 81,3 % pour les relations). Ce corpus représente un *gold standard* pour l'entraînement et l'évaluation des modèles de TALN dédiés aux maladies rares, comblant un besoin critique identifié dans la littérature.

### 2.5.3 Bases de données génomiques et phénotypiques

- **ClinVar** : base de données des variants génétiques et de leurs associations avec les conditions médicales, utilisée pour l'annotation des variants dans les pipelines diagnostiques comme Fabric GEM (De La Vega et al., 2021).

- **Orphadata** : base de données en accès libre dérivée d'Orphanet, fournissant des informations structurées sur les maladies rares, leurs gènes associés, les classifications et l'épidémiologie.

- **OMIM** (*Online Mendelian Inheritance in Man*) : catalogue des gènes humains et des conditions génétiques, utilisé comme référence dans les systèmes de prioritisation de variants et les outils de corrélation phénotype-génotype.

---

## 2.6 Approches Hybrides : Combinaison de l'Apprentissage Profond et des Systèmes à Base de Règles

### 2.6.1 Justification des approches hybrides

L'analyse de la littérature révèle une convergence croissante vers des approches hybrides combinant les forces respectives de l'apprentissage profond et des systèmes à base de règles. Cette tendance est motivée par plusieurs constats :

1. **Les modèles neuronaux** (BERT, ClinicalBERT, etc.) excellent dans la capture des représentations sémantiques contextuelles et l'apprentissage à partir de données brutes, mais peuvent manquer de précision sur des aspects réglementaires ou des contraintes logiques strictes.

2. **Les systèmes à base de règles** offrent transparence, explicabilité et contrôle fin sur les transformations de données, mais souffrent de limitations en matière de généralisation et d'adaptation à de nouveaux domaines.

3. **Les approches hybrides** capitalisent sur les avantages des deux paradigmes, en utilisant les modèles neuronaux pour l'extraction et la compréhension sémantique, et les règles pour la validation, la normalisation et la détection d'incohérences.

### 2.6.2 Exemples d'architectures hybrides dans la littérature

**Structuration de textes cliniques.** Borisova et al. (2021) illustrent cette approche dans le contexte de la médecine bulgare : ClinicalBERT est utilisé pour l'encodage sémantique des diagnostics, tandis qu'un système à base de règles assure l'extraction des symptômes via la recherche par similarité et la correspondance lexicale. Cette combinaison permet de traiter efficacement les textes cliniques dans une langue à faibles ressources.

**Extraction d'informations d'essais cliniques.** Kim et al. (2021) proposent CT-BERT, un framework hybride où BioBERT assure la NER, tandis qu'un modèle à base de règles gère l'extraction de relations. De manière notable, le modèle à base de règles surpasse les modèles d'apprentissage automatique pour l'extraction de relations dans ce domaine spécifique, illustrant que la combinaison judicieuse de méthodes peut produire des résultats supérieurs à chacune d'entre elles prise individuellement.

**Normalisation d'entités.** Sun et Tao (2023) combinent SapBERT (deep learning) pour la normalisation basée sur la similarité sémantique avec des règles personnalisées pour gérer les cas spécifiques (entités avec préfixes négatifs, correspondance exacte prioritaire), atteignant une précision de 94 % — un résultat difficilement atteignable par l'une ou l'autre approche seule.

**Identification des maladies rares.** Dong et al. (2021, 2023) utilisent des représentations contextuelles BERT combinées avec des règles de supervision faible basées sur la longueur des mentions et la prévalence des maladies pour améliorer la précision du *entity linking* pour les maladies rares.

---

## 2.7 Tableau Comparatif des Travaux Existants

| **Référence** | **Approche** | **Objectif** | **Modèle/Méthode** | **Données** | **Performance** | **Limitations** |
|---|---|---|---|---|---|---|
| Alsentzer et al., 2019 | NLP clinique | Embeddings cliniques | ClinicalBERT (MIMIC-III) | MIMIC-III | ↑ NER, MedNLI | Dégradation sur désidentification |
| Borisova et al., 2021 | Hybride | Structuration textes cliniques | MBG-ClinicalBERT + règles | Textes médicaux bulgares | Encodage diagnostics + extraction symptômes | Langue faiblement dotée, NER limité |
| Kim et al., 2021 | Hybride | Extraction info essais cliniques | CT-BERT (BioBERT + règles) | Essais cliniques | SOTA NER + extraction relations | Domaine spécifique |
| Dong et al., 2021/2023 | Ontologique + supervision faible | Identification maladies rares | SemEHR + UMLS-ORDO + règles | Notes cliniques multi-sites | ↑ Précision significative | Contextes négatifs, rareté des données |
| Li et al., 2025 | NER biomédical | Extraction entités médicales | PubMedBERT + Few-shot | Multi-corpus NER | PubMedBERT meilleur ; Span supérieur | Transférabilité inter-domaines |
| Xu et al., 2025 | NER + KG | NER dossiers médicaux chinois | ClinicalBERT + TransE + BiLSTM-CRF | EMR chinois | F1 = 89,44 % | Spécifique au chinois |
| Sun & Tao, 2023 | Pipeline NER+NEN | Extraction info essais AD | CLAMP (CRF) + SapBERT + règles | 1 508 essais AD | NER F1 = 0,816 ; NEN acc = 0,940 | Gestion des abréviations limitée |
| Mandal et al., 2022 | Non supervisé | Raisonnement numérique phénotypes | ClinicalBERT + connaissances ext. | Textes cliniques | ↑ vs méthodes supervisées/non supervisées | Complexité du raisonnement |
| Schaefer et al., 2020 | Revue de portée | Systèmes diagnostic maladies rares | Analyse de 68 études | Multi-sources | — | Manque standardisation évaluation |
| De La Vega et al., 2021 | IA diagnostic | Interprétation génomique | Fabric GEM (Bayesian AI) | 179 cas pédiatriques | 92 % top 2 gènes causaux | Système commercial |
| Weng et al., 2025 | IA générative | Agrégation de preuves | EvAgg (pipeline 3 modules) | Littérature scientifique | -34 % temps de revue | Dépendance à la qualité de la littérature |
| Chen et al., 2023 | LLM prompting | Identification maladies rares | MVP (vote multi-LLMs) | MIMIC-IV dérivé | ≈ Self-Consistency | Coût computationnel LLMs |
| Williams et al., 2024 | LLM spécialisé + RAG | Info maladies rares (SED) | Zebra-Llama + RAG | Littérature + forums | ↑ exhaustivité, précision, clarté | Spécifique à une maladie |
| Martínez-deMiguel et al., 2021 | Corpus annoté | Corpus NLP maladies rares | Annotation manuelle | Résumés scientifiques | IAA F1 = 83,5 % entités | Taille limitée du corpus |
| Rei et al., 2024 | Classification textes | Classification rare vs non-rare | RoBERTa + MeSH/Mondo | PubMed + presse | F1 = 85 % (abstracts), 71 % (news) | Hétérogénéité des données |

---

## 2.8 Limitations des Systèmes Existants et Lacunes de la Recherche

L'analyse approfondie de la littérature met en évidence plusieurs limitations récurrentes et des lacunes significatives dans la recherche actuelle :

### 2.8.1 Limitations techniques

1. **Fragmentation des pipelines** : les systèmes existants traitent généralement des aspects isolés du traitement clinique — extraction d'entités seule, normalisation seule, ou diagnostic seul — sans offrir un pipeline intégré de pré-analyse couvrant l'ensemble de la chaîne, de l'extraction brute à la structuration du dossier patient.

2. **Performances de la NER clinique** : malgré des progrès significatifs, les performances des modèles NER en contexte clinique restent imparfaites, particulièrement pour les entités complexes, les abréviations spécifiques aux institutions, et les phénotypes exprimés numériquement (Mandal et al., 2022 ; Sun & Tao, 2023).

3. **Normalisation et linking d'entités** : la correspondance entre les entités extraites et les terminologies standardisées (UMLS, ORDO, HPO) reste un défi majeur, en particulier pour les entités avec des préfixes négatifs, les abréviations, les expressions complexes non présentes dans les terminologies (Sun & Tao, 2023), et les contextes négatifs (Dong et al., 2021).

4. **Explicabilité et confiance** : la revue de Schaefer et al. (2020) identifie un besoin critique d'explicabilité des systèmes d'aide au diagnostic, un facteur essentiel pour l'adoption clinique.

### 2.8.2 Limitations liées aux données

1. **Rareté des données annotées** : le paradoxe fondamental des maladies rares se reflète dans la disponibilité des données. Les corpus annotés pour les maladies rares sont extrêmement limités (Martínez-deMiguel et al., 2021), limitant l'entraînement et l'évaluation des modèles supervisés.

2. **Barrière linguistique** : la majorité des modèles et des corpus sont en anglais (MIMIC-III/IV, PubMed), créant un fossé pour les contextes cliniques francophones ou dans d'autres langues à faibles ressources (Borisova et al., 2021 ; Rei et al., 2024).

3. **Hétérogénéité des données** : les notes cliniques varient considérablement entre les institutions, les spécialités et les praticiens, limitant la transférabilité des modèles.

### 2.8.3 Lacune principale identifiée

**Aucun des travaux analysés ne propose un module intégré de pré-analyse clinique spécifiquement conçu pour préparer et structurer les données cliniques textuelles en amont du diagnostic des maladies rares.** Les systèmes existants se concentrent soit sur l'extraction d'entités (NER), soit sur l'identification de maladies spécifiques, soit sur le diagnostic génomique, mais aucun ne propose un pipeline hybride complet qui :

- extrait les entités cliniques pertinentes (symptômes, antécédents, traitements) des textes non structurés ;
- normalise ces entités selon les ontologies standardisées (UMLS, ORDO, HPO) ;
- détecte les incohérences et les contradictions dans les données cliniques ;
- structure les informations en un dossier patient standardisé exploitable par les systèmes diagnostiques en aval ;
- combine les forces de ClinicalBERT pour la compréhension sémantique et les règles pour la validation et la normalisation.

---

## 2.9 Positionnement de la Contribution Proposée

Notre projet de recherche vise à combler cette lacune en concevant un **module de pré-analyse clinique hybride** qui se positionne à l'intersection de plusieurs courants de recherche identifiés dans cet état de l'art.

### 2.9.1 Architecture proposée

L'architecture hybride envisagée s'inspire directement des enseignements de la littérature :

- **ClinicalBERT** pour l'extraction d'entités cliniques et les représentations sémantiques contextuelles, s'appuyant sur les travaux de Alsentzer et al. (2019) et les résultats comparatifs de Li et al. (2025) montrant les avantages des modèles spécialisés sur le domaine clinique.

- **Systèmes à base de règles** pour la validation, la normalisation et la détection d'incohérences, suivant les approches hybrides démontrées efficaces par Borisova et al. (2021), Kim et al. (2021) et Sun & Tao (2023).

- **Intégration ontologique** exploitant UMLS, ORDO et HPO pour la normalisation des entités, s'inspirant des pipelines de Dong et al. (2021, 2023) pour la liaison Texte-UMLS-ORDO.

### 2.9.2 Contributions attendues

1. **Un pipeline intégré de pré-analyse** : contrairement aux systèmes existants qui traitent des aspects isolés, notre module proposera une chaîne de traitement complète de l'extraction à la structuration.

2. **Une approche hybride justifiée** : la combinaison de ClinicalBERT et de règles est validée par de multiples études comme l'approche la plus efficace pour les tâches cliniques complexes.

3. **Un focus sur les maladies rares** : en intégrant les ontologies spécialisées (ORDO, HPO) et en ciblant la structuration des données cliniques pertinentes pour le diagnostic rare, notre système adresse un besoin identifié mais non satisfait dans la littérature.

4. **La détection d'incohérences** : cet aspect, peu abordé dans les travaux existants, constitue une contribution originale visant à améliorer la qualité des données cliniques en amont du diagnostic.

---

## 2.10 Conclusion

Cet état de l'art a mis en lumière les avancées significatives réalisées dans le traitement automatique du langage naturel clinique, l'aide au diagnostic des maladies rares et l'exploitation des ontologies biomédicales. L'émergence des modèles de langage pré-entraînés comme ClinicalBERT, combinée à l'utilisation des ontologies standardisées et des approches hybrides, ouvre des perspectives prometteuses pour l'automatisation de la pré-analyse clinique.

Cependant, notre analyse révèle qu'aucun système existant ne propose un module intégré de pré-analyse clinique spécifiquement conçu pour préparer les données textuelles en amont du diagnostic des maladies rares. C'est précisément cette lacune que notre projet vise à combler, en proposant un module hybride combinant ClinicalBERT pour l'extraction sémantique et des méthodes à base de règles pour la validation et la structuration, le tout intégré à des ontologies standardisées (UMLS, ORDO, HPO) afin de produire un dossier patient structuré et fiable, exploitable par les systèmes diagnostiques.

---

## Références

- Alsentzer, E., Murphy, J.R., Boag, W., et al. (2019). Publicly available clinical BERT embeddings. *Proceedings of the 2nd Clinical Natural Language Processing Workshop*, pp. 72–78.
- Borisova, E., Georgiev, G., & Nenova, G. (2021). Hybrid method for clinical text structuring. *Proceedings of the Student Research Workshop at RANLP 2021*, pp. 198–204.
- Chen, Z., Jia, K., & Shen, L. (2023). Models-Vote Prompting: An ensemble prompting approach for few-shot rare disease identification. *arXiv:2308.12890*.
- De La Vega, F.M., Chowdhury, S., Moore, B., et al. (2021). Artificial intelligence enables comprehensive genome interpretation and nomination of candidate diagnoses for rare genetic diseases. *Genome Medicine*, 13, 153.
- Dong, H., Suárez-Paniagua, V., Zhang, H., et al. (2021). Rare disease identification from clinical notes using ontologies and weak supervision. *Proceedings of AMIA Annual Symposium*.
- Dong, H., Suárez-Paniagua, V., Zhang, H., et al. (2023). An ontology-driven and weakly supervised framework for rare disease identification from clinical notes. *BMC Medical Informatics and Decision Making*, 23, 181.
- Gu, Y., Tinn, R., Cheng, H., et al. (2022). Domain-specific language model pretraining for biomedical natural language processing. *ACM Transactions on Computing for Healthcare*, 3(1), 1–23.
- Huang, K., Altosaar, J., & Ranganath, R. (2019). ClinicalBERT: Modeling clinical notes and predicting hospital readmission. *arXiv:1904.05342*.
- Kim, Y., Lam, S., Satya, K., et al. (2021). Clinical Trial Information Extraction with BERT. *Proceedings of the 5th Clinical Natural Language Processing Workshop*.
- Lee, J., Yoon, W., Kim, S., et al. (2020). BioBERT: A pre-trained biomedical language representation model for biomedical text mining. *Bioinformatics*, 36(4), 1234–1240.
- Li, J., Chen, Q., et al. (2025). A comparative study of pre-trained language models for named entity recognition in clinical trial eligibility criteria. *BMC Medical Informatics and Decision Making*, 22.
- Mandal, A., Cambria, E., & Poria, S. (2022). Unsupervised methodology for numerical reasoning in clinical text. *arXiv:2204.10202*.
- Martínez-deMiguel, C., Segura-Bedmar, I., & Chacón-Solano, E. (2021). The RareDis corpus: A gold standard for rare disease NLP. *arXiv:2108.01204*.
- Peng, Y., Yan, S., & Lu, Z. (2019). Transfer learning in biomedical natural language processing: An evaluation of BERT and ELMo on ten benchmarking datasets. *Proceedings of the 2019 Workshop on Biomedical Natural Language Processing*.
- Rei, L., Pita Costa, J., & Zdolšek Draksler, T. (2024). Automatic classification and visualization of text data on rare diseases. *Journal of Personalized Medicine*, 14(5), 545.
- Schaefer, J., Lehne, M., Schepers, J., et al. (2020). The use of machine learning in rare diseases: A scoping review. *Orphanet Journal of Rare Diseases*, 15, 145.
- Sun, Z. & Tao, C. (2023). Named entity recognition and normalization for Alzheimer's Disease eligibility criteria. *Proceedings of IEEE International Conference on Healthcare Informatics*, pp. 558–564.
- Weng, C., et al. (2025). Evidence Aggregator: A generative AI tool for rare disease diagnosis. *bioRxiv:2025.03.10.642480*.
- Williams, S., et al. (2024). Zebra-Llama: A context-aware LLM for Ehlers-Danlos Syndrome. *arXiv:2411.02657*.
- Xu, X., Li, Z., Zhang, H., & Ma, K. (2025). Named entity recognition for Chinese electronic medical records by integrating knowledge graph and ClinicalBERT. *Frontiers in Artificial Intelligence*, 8, 1634774.
- Yuan, C., Ryan, P.B., Ta, C., et al. (2019). Criteria2Query: A natural language interface to clinical databases. *Journal of the American Medical Informatics Association*, 26(4), 294–305.
