"""Five-minute overview deck: python tools/make_overview.py"""
from style import ROOT, Deck

d = Deck()
d.title_slide("Course overview, five minutes  |  Manidip Debnath")
d.table("Five projects, five questions", [["Homework", "Question"], ["1  Breast cancer", "Linear model or decision tree?"],
        ["2  Naive Bayes", "How well does a simple filter catch spam?"], ["3  Fraud", "What helps when fraud is very rare?"],
        ["4  Readmission", "Does hyperparameter tuning help?"], ["5  Insurance costs", "What does regularization change?"]])
d.bullets("HW1: Logistic Regression beat the tree", ["Wisconsin diagnostic data, stratified 80/20 split.", "Models built with scikit-learn and from scratch.",
          "Limit: 114 test cases from one source. Not for clinical use."], [("0.982", "Logistic Regression accuracy"), ("0.939", "Decision Tree accuracy")])
d.bullets("HW2: a simple filter did well", ["Gaussian Naive Bayes on Wine; Multinomial Naive Bayes on Enron-Spam.", "Duplicates removed before splitting.",
          "Limit: only Enron mail."], [("28,936", "emails"), ("0.987", "spam test accuracy")])
d.bullets("HW3: Random Forest led on rare fraud", ["Compared with Logistic Regression, with and without SMOTE.", "SMOTE raised recall but precision fell to 0.058.",
          "Limit: about two days of transactions."], [("0.173%", "fraud"), ("0.837", "Random Forest AUPRC")])
d.bullets("HW4: the signal is weak", ["Submitted choice: HistGradientBoosting; tuning gain +0.002.", "A later, wider extension chose XGBoost; its test set is a second look.",
          "Limit: modest predictive performance."], [("0.228", "submitted test PR-AUC"), ("0.114", "base rate")])
d.bullets("HW5: features mattered more than lambda", ["Library and from-scratch code chose the same lambda in all four settings.",
          "Degree-2 features raised ridge R² from 0.771 to 0.829.", "Limit: one 268-row test split."], [("0.829", "ridge test R²")])
d.bullets("What the five have in common", ["Fit preprocessing on training data only.", "Choose the metric to match the problem.",
          "Say what was tested once, and what was looked at again.", "State what a result does not show."])
d.save(ROOT / "docs/Course_Overview.pptx")
