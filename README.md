# Phish360 : détection multimodale du phishing

**Big Data et Deep Learning** · TEK-UP University · 5e année Data Science & Intelligence Artificielle · 2026–2027

**Équipe :** Syrine Bejaoui, Maryem Jbeli, Yosri Karchoud, Saif Sbaiti
**Encadrante :** Mme Sawssen Jalel

Phish360 détecte les pages de phishing en combinant **quatre modalités** d'une page web :
l'URL, le texte HTML, la capture d'écran et 35 features techniques. Les données sont ingérées et
prétraitées en distribué avec **Apache Spark**, puis classées par des modèles **deep learning** (PyTorch)
combinés par fusion.

📄 Rapport complet : [`rapports/Rapport_Final_Phish360.pdf`](rapports/Rapport_Final_Phish360.pdf)

![Interface Phish360](docs/images/interface_accueil.png)

## Résultats clés

| | Fusion stacking | Meilleure modalité seule | Gain |
| --- | --- | --- | --- |
| **RQ1** : découpage aléatoire | **F1 0,956** (IC 95 % 0,948–0,964) | XGBoost technique 0,939 | +0,017, significatif |
| **RQ2** : anciennes → récentes campagnes | **F1 0,933** (IC 95 % 0,919–0,946) | DistilBERT 0,901 | +0,032, significatif |
| **Perte due au temps** (contrôle − RQ2) | **−0,020** | XGBoost technique −0,058 | 3× plus robuste |

- **RQ1** : la fusion des 4 modalités bat significativement chaque modalité seule (bootstrap apparié et test de McNemar).
- **RQ2** : la fusion par stacking résiste au temps aussi bien que les modalités les plus stables (texte, URL) ; les fusions MLP, plus riches, vieillissent moins bien.
- **RQ3** : accélération de 2,3× sur 4 cœurs ; 3,5× plus de pages ne coûtent que 2,3× plus de temps.

<p align="center">
  <img src="docs/images/final_f1_rq1.png" width="49%">
  <img src="docs/images/final_rq2_derive.png" width="49%">
</p>

## Architecture

```
Dataset brut (10 748 pages)
   └─ Spark : ingestion Parquet → EDA / nettoyage (10 603 pages) → prétraitement des 4 modalités
         ├─ URL          → CharCNN        (128 dim.)
         ├─ Texte HTML   → DistilBERT     (256 dim.)
         ├─ Capture      → ResNet18       (256 dim.)
         └─ 35 features  → XGBoost
               └─ Fusion : stacking / MLP concat / MLP à portes
                     └─ Évaluation (IC 95 %, tests appariés) → Explicabilité → Interface
```

| Protocole | Principe | Entraînement | Validation | Test |
| --- | --- | --- | --- | --- |
| RQ1 | trainval → test | 7 049 | 830 | 2 724 |
| RQ2 | copyright ≤ 2018 → récent | 4 177 | 490 | 3 385 |
| Contrôle RQ2 | mêmes pages, tirage aléatoire | 4 196 | 471 | 3 385 |

## Organisation du code

| Tâche | Script | Rôle |
| --- | --- | --- |
| 1 | `check_env.py`, `hello_spark.py` | vérification de l'environnement |
| 2 | `ingest.py`, `quality_report.py` | ingestion distribuée vers Parquet, rapport de qualité |
| 3 | `extract_meta.py`, `eda.py`, `clean_index.py`, `rq2_split.py` | EDA, nettoyage, axe temporel RQ2 |
| 4 | `preprocess.py` | prétraitement distribué des 4 modalités |
| 5 | `baselines.py` | baselines Spark MLlib |
| 6 | `url_charcnn.py` | CharCNN sur l'URL |
| 7 | `html_distilbert.py` | DistilBERT sur le texte HTML |
| 8 | `img_resnet18.py` | ResNet18 sur la capture d'écran |
| 9 | `fusion.py` | 3 fusions + ablation (15 combinaisons) |
| 10 | `evaluate_final.py` | comparaison finale, IC 95 %, tests appariés |
| 11 | `benchmark_rq3.py` | passage à l'échelle (volume, cœurs) |
| 12 | `explain.py` | SHAP, Grad-CAM, mots DistilBERT, analyse d'erreurs |
| – | `app/phish360_app.py` | interface Streamlit |

## Installation (Windows)

Prérequis : Python 3.11, Java 17, `HADOOP_HOME` avec `winutils.exe` et `hadoop.dll`, GPU NVIDIA conseillé.

```powershell
.\setup_venv.ps1 -Gpu
.\.venv\Scripts\Activate.ps1
python src\check_env.py
```

Les données ne sont pas dans ce dépôt (volume et pages de phishing réelles).

## Exécution

```powershell
# Sprint 1 : pipeline Spark
python src\ingest.py "C:/bigdata/Phish360"
python src\quality_report.py
python src\extract_meta.py
python src\eda.py
python src\clean_index.py
python src\rq2_split.py
python src\preprocess.py
python src\baselines.py

# Sprint 2 : modèles deep
python src\url_charcnn.py
python src\html_distilbert.py --batch 8 --accum 2
python src\img_resnet18.py

# Fusion, évaluation finale, explicabilité
.\run_final.ps1

# Benchmark RQ3
python src\benchmark_rq3.py

# Interface
.\lancer_interface.ps1
```

## Interface de démonstration

L'application Streamlit lit directement les résultats du projet : vue d'ensemble, analyseur de pages
(Grad-CAM et mots DistilBERT calculés en direct), comparaison des modèles, robustesse dans le temps,
fusion et ablation, explicabilité, benchmark RQ3.

![Analyseur](docs/images/interface_gradcam.png)
![Comparaison](docs/images/interface_comparaison.png)

## Explicabilité

Le ResNet18 repère surtout le **formulaire de connexion isolé** typique des kits de phishing (Grad-CAM) ;
les features techniques décisives sont la longueur du texte, le nombre de liens et les liens vides (SHAP) ;
la première cause d'erreur de la fusion est l'absence de texte visible (29 % d'erreur contre 3 %).

![Grad-CAM](docs/images/gradcam_rq2.png)

## Environnement

Python 3.11, PySpark 4.1, Java 17, PyTorch (CUDA), Hugging Face Transformers, scikit-learn, XGBoost,
SHAP, Streamlit, Plotly. Entraînements sur NVIDIA GTX 1650 (4 Go) et RTX 3050 (6 Go).
