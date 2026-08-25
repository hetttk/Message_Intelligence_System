# Message Intelligence System — Spam vs Legitimate Message Classifier

## 🎯 Objective
A classification system that identifies whether incoming digital messages are **Spam (1)** or **Legitimate (0)**, built by combining probability theory with distance-based (KNN), margin-based (SVM), and probabilistic (Naive Bayes) classifiers.

## 📂 Repository Contents
| File | Description |
|---|---|
| `Message_Intelligence_System.ipynb` | Main Jupyter Notebook — full implementation: EDA, preprocessing, KNN, SVM, Naive Bayes, evaluation, comparison, and final report |
| `Message_Intelligence_Dataset_5200.csv` | Dataset of 5,200 labeled messages with engineered numerical features |
| `Theory_Concepts.pdf` | Written explanation of conditional probability, Bayes' Theorem, and classifier assumptions (Part A) |
| `README.md` | This file |

## 🧪 Dataset
5,200 messages with the following input features:
- `message_length`, `word_count`, `num_urls`, `num_digits`, `num_special_chars`
- `spam_keyword_score`, `legit_keyword_score`
- `sender_activity_score`, `sender_account_age_days`, `messages_sent_last_24h`
- `hour_of_day`, `day_of_week`

**Target:** `spam_label` (0 = Legitimate, 1 = Spam)

## ⚙️ How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook Message_Intelligence_System.ipynb
```
Run all cells top to bottom. The notebook is self-contained (loads the CSV from the same directory).

## 📊 Models Implemented
1. **K-Nearest Neighbors (KNN)** — tuned across K = 1…21, Euclidean vs Manhattan distance
2. **Support Vector Machine (SVM)** — Linear, RBF, and Polynomial kernels
3. **Gaussian Naive Bayes** — with manual Bayes' Theorem posterior calculation for sample messages

## 📈 Results Summary
All three models achieve near-perfect performance (Accuracy/Precision/Recall/F1 ≈ 1.00) on this dataset, because the engineered keyword-score features are almost perfectly separable between classes. See the notebook's **Part F** and **Part G** for full metrics, plots, and a discussion of what this implies for real-world deployment (feature leakage caution, recommended production model, and precision-favoring threshold tuning).

## ✅ Business Recommendation
Deploy **Linear SVM** as the primary classifier (compact, efficient, high-margin), with **Naive Bayes** as an explainable fallback for real-time/low-latency scenarios. See notebook Part G for full reasoning.

## 👤 Author
Data Science Project — Message Intelligence System (Supervised Learning)
