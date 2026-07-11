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
├── notebooks/        # Exploratory and milestone notebooks (EDA, experiments, Kaggle notebook mirror)
├── src/
│   ├── train.py       # Model training / fine-tuning logic
│   ├── inference.py    # Loads trained model(s), generates Kaggle submission predictions
│   └── utils.py        # Shared utilities: data loading, preprocessing, MAP@3 metric, etc.
├── reports/          # Milestone and final project reports (PDF/Markdown)
├── models/           # Saved/trained model artifacts (kept out of git via .gitignore where large)
├── requirements.txt  # Python dependencies
└── README.md
```

## Branching Workflow

Each milestone is developed on its own `milestone-N` branch, then merged into `main` once
complete. Milestone branches are kept in the repo (not deleted) for evaluation and audit
purposes. See course guidelines for the full branching policy.

## Setup

```
pip install -r requirements.txt
```
