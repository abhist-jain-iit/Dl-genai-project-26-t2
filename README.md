# Smart MCQ Solver — Deep Learning & GenAI Project

**Name:** Abhist Jain
**Roll No:** 21F3000201
**Course:** Introduction to DL and GenAI Project [BSDA2001P]
**Kaggle Competition:** Smart MCQ Solver Challenge (MAP@3)

## Problem Statement

Given a question `prompt` with five answer choices (A–E), predict the top three most
likely correct answers in ranked order. Evaluated via Mean Average Precision at 3 (MAP@3).

## Repository Structure

```
.
├── data/
│   ├── train.csv      # Competition training set (prompt, options A-E, answer)
│   └── test.csv        # Competition test set (no answer column)
├── submission/
│   └── sample_submission.csv
├── notebooks/
│   ├── dl-21f3000201-notebook-t22026.ipynb  # The actual Kaggle competition notebook (mirrors what's
│   │                                          # submitted on Kaggle): dummy baseline, then the real,
│   │                                          # evolving pipeline (data cleaning, EDA, feature engineering,
│   │                                          # RAG-lite, models, ensembling), with each milestone's quiz
│   │                                          # code kept below as a commented, graded reference block.
│   ├── milestone-1.ipynb   # Milestone 1 quiz: EDA, TF-IDF, cosine similarity, MAP@3
│   ├── milestone-2.ipynb   # Milestone 2 quiz: HF transformers/datasets, BERT internals, MiniLM, zero-shot
│   ├── milestone-3.ipynb   # Milestone 3 quiz: FAISS retrieval, Cross-Encoder reranking, RAG
│   └── milestone-4.ipynb   # Milestone 4 quiz: MCQ formatting, AutoModelForMultipleChoice, LoRA fine-tuning
├── src/
│   ├── train.py        # Model training / fine-tuning logic (to be filled in alongside Model 2/3)
│   ├── inference.py     # Loads trained model(s), generates Kaggle submission predictions
│   └── utils.py         # Shared utilities: data loading, preprocessing, MAP@3 metric, etc.
├── reports/           # Milestone and final project reports (PDF/Markdown)
├── models/            # Saved/trained model artifacts (kept out of git via .gitignore where large)
├── requirements.txt   # Python dependencies
└── README.md
```

## Branching Workflow

Two kinds of branches, both permanent (never deleted, kept for evaluation/audit):

- **`milestone-N`** — one per course milestone (1-5). Each holds that milestone's self-contained quiz-answer notebook, merged into `main` once complete.
- **`Model-Dev-*`** — the main competition pipeline's own development branches (e.g. `Model-Dev-EDA`, `Model-Dev-Advanced-EDA`, `Model-Dev-FeatureEng-RAG-Scratch`), building up `dl-21f3000201-notebook-t22026.ipynb` section by section: data cleaning → EDA → feature engineering → RAG-lite → models → ensembling → final submission.

See course guidelines for the full branching policy.

## Setup

```
pip install -r requirements.txt
```
