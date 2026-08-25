<div align="center">

# 📨 Message Intelligence System
### Spam vs. Legitimate Message Classifier

*Combining probability theory with distance-based, margin-based, and probabilistic machine learning*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-2ea44f?style=flat-square)
![License](https://img.shields.io/badge/License-Educational-lightgrey?style=flat-square)

</div>

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Objective](#-objective)
- [Repository Structure](#-repository-structure)
- [Dataset](#-dataset)
- [Approach & Pipeline](#-approach--pipeline)
- [Models Implemented](#-models-implemented)
- [Results](#-results)
- [Key Insights](#-key-insights)
- [How to Run](#-how-to-run)
- [Business Recommendation](#-business-recommendation)
- [Tech Stack](#-tech-stack)
- [Author](#-author)

---

## 🧠 Overview

Spam messages waste time, spread scams, and erode trust in digital communication. This project builds a **Message Intelligence System** — a machine learning pipeline that automatically classifies incoming messages as **Legitimate** or **Spam** using numerical and behavioral signals extracted from message data.

The project doesn't just train a model — it walks through the full data science lifecycle: probability theory foundations → data preprocessing → three different classifier families → rigorous evaluation → a final business-facing report.

## 🎯 Objective

> Design a classification system that identifies whether incoming digital messages are **Spam (1)** or **Legitimate (0)**, by combining **probability theory** with **distance-based**, **margin-based**, and **probabilistic** classifiers — and analyze how different assumptions impact model performance.

| Label | Meaning |
|:---:|---|
| `0` | ✅ Legitimate Message |
| `1` | 🚫 Spam Message |

---

## 📂 Repository Structure

```
📦 message-intelligence-system
├── 📓 Message_Intelligence_System.ipynb      # Main notebook — full implementation
├── 📊 Message_Intelligence_Dataset_5200.csv  # Dataset (5,200 labeled messages)
├── 📄 Theory_Concepts.pdf                    # Written theory: Bayes' Theorem, probability, assumptions
└── 📘 README.md                              # You are here
```

---

## 🗂 Dataset

**5,200 messages** with engineered numerical and behavioral features.

<details>
<summary><strong>📑 Click to expand feature list</strong></summary>

| Feature | Description |
|---|---|
| `message_length` | Character length of the message |
| `word_count` | Number of words in the message |
| `num_urls` | Number of URLs found in the message |
| `num_digits` | Count of numeric digits |
| `num_special_chars` | Count of special characters (`!`, `$`, `%`, etc.) |
| `spam_keyword_score` | Score based on spam-associated keywords |
| `legit_keyword_score` | Score based on legitimate-context keywords |
| `sender_activity_score` | Behavioral signal for sender activity |
| `sender_account_age_days` | Age of the sender's account, in days |
| `messages_sent_last_24h` | Sender's message volume in the last 24 hours |
| `hour_of_day` | Hour the message was sent |
| `day_of_week` | Day the message was sent |
| **`spam_label`** | 🎯 Target — `0` = Legitimate, `1` = Spam |

</details>

**Class Balance:** ~81% Legitimate · ~19% Spam — a realistic, imbalanced split, which is why the project evaluates models on **Precision, Recall, and F1**, not just Accuracy.

---

## ⚙️ Approach & Pipeline

```mermaid
flowchart LR
    A[Raw Dataset] --> B[Missing Value<br/>Imputation]
    B --> C[Train/Test Split]
    C --> D[Feature Scaling]
    D --> E[KNN]
    D --> F[SVM]
    D --> G[Naive Bayes]
    E --> H[Evaluation &<br/>Comparison]
    F --> H
    G --> H
    H --> I[Final Report &<br/>Recommendation]
```

1. **Data Cleaning** — median imputation for missing behavioral features
2. **Preprocessing** — 80/20 train-test split, `StandardScaler` feature scaling
3. **Modeling** — train three different classifier families
4. **Evaluation** — Accuracy, Precision, Recall, F1, confusion matrices
5. **Reporting** — theory-grounded discussion of results + deployment recommendation

---

## 🤖 Models Implemented

| # | Model | Family | Key Idea |
|:---:|---|---|---|
| 1️⃣ | **K-Nearest Neighbors (KNN)** | Distance-based | Classifies by majority vote of the K closest points |
| 2️⃣ | **Support Vector Machine (SVM)** | Margin-based | Finds the max-margin hyperplane (Linear & RBF kernels) |
| 3️⃣ | **Naive Bayes (Gaussian)** | Probabilistic | Applies Bayes' Theorem with a feature-independence assumption |

Each model is tuned, evaluated, and explained with a written interpretation directly in the notebook.

---

## 📈 Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|:---:|:---:|:---:|:---:|
| 🔵 KNN (k=5) | 1.00 | 1.00 | 1.00 | 1.00 |
| 🟢 SVM (RBF) | 1.00 | 1.00 | 1.00 | 1.00 |
| 🟠 Naive Bayes | 1.00 | 1.00 | 1.00 | 1.00 |

All three models achieve **near-perfect performance** on this dataset — see [Key Insights](#-key-insights) below for why, and what that means for real-world deployment.

---

## 💡 Key Insights

> ⚠️ **Why is accuracy 100%?**
> The engineered features `spam_keyword_score` and `legit_keyword_score` almost perfectly separate the two classes in this dataset. That's great for learning the mechanics of each classifier, but it also means these near-perfect scores shouldn't be mistaken for real-world performance — production spam filters face far noisier, evolving data.

- 🧮 **Naive Bayes** confirms Bayes' Theorem in practice: strong feature evidence overwhelms the class prior, pushing posterior probabilities toward 0 or 1.
- 📐 **SVM (Linear)** needs only a handful of support vectors — a sign the classes are cleanly separable and the model is very efficient at inference time.
- 📍 **KNN** achieves zero misclassifications even at k=1, again reflecting how distinct the two classes are in feature space.

---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd message-intelligence-system

# 2. Install dependencies
pip install pandas numpy scikit-learn matplotlib jupyter

# 3. Launch the notebook
jupyter notebook Message_Intelligence_System.ipynb
```

Run all cells top to bottom — the notebook loads `Message_Intelligence_Dataset_5200.csv` from the same directory, so no extra setup is needed. ✅

---

## 💼 Business Recommendation

1. **Deploy Linear SVM** as the primary classifier — compact, efficient, and easy to monitor.
2. **Use Naive Bayes as an explainable fallback** for low-latency scenarios or when a human-readable "why was this flagged" reason is needed.
3. **Avoid KNN at scale** — comparing against the full training set on every prediction doesn't scale well as message volume grows.
4. **Retrain regularly** — keyword-based features go stale as spam tactics evolve; monitor for performance drift over time.
5. **Favor precision at the decision threshold** — a false positive (blocking a real message) tends to hurt user trust more than an occasional spam message slipping through.

---

## 🛠 Tech Stack

<div align="left">

![Python](https://img.shields.io/badge/-Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/-Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/-NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/-scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/-Matplotlib-11557C?style=flat-square)
![Jupyter](https://img.shields.io/badge/-Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

</div>

---

## 👤 Author

**Data Science Project** — Message Intelligence System
*Supervised Learning · Probability Theory · Classification*

<div align="center">

⭐ **If this project helped you, consider giving the repo a star!** ⭐

</div>
