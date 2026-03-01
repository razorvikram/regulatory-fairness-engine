Automated Regulatory Fairness & Model Governance Engine
🚀 Overview
(pip install fastapi uvicorn pandas numpy scikit-learn fairlearn shap requests)
This project implements an end-to-end Regulatory Fairness & Model Governance Engine designed for financial lending systems.
It evaluates model bias, applies fairness mitigation, generates explainability insights, and produces automated FCA-style compliance reports.

The solution helps banks demonstrate that AI-driven lending decisions are fair, explainable, and audit-ready.

🎯 Problem Statement

Financial institutions must prove that lending models:

Do not unfairly discriminate across protected groups

Provide explainable decisions

Meet regulatory governance requirements (FCA / Responsible AI)

Manual audits are slow and costly. This system automates fairness analysis and governance reporting.

💼 Business Impact

Reduced regulatory risk through fairness validation

Faster audit preparation with automated reports

Improved model transparency and governance posture

Standardized fairness monitoring pipeline

🏗️ Architecture
Pipeline Flow

Batch extract loan decision data

Train base ML model

Apply fairness mitigation

Compute fairness metrics

Generate SHAP explainability

Create GenAI governance report

Store results in audit data mart

Visualize results via dashboard

🤖 Models Used
Machine Learning Models

Logistic Regression

Core credit decision model

Handles classification of loan approval status

Fairlearn ThresholdOptimizer

Fairness post-processing model

Enforces Equalized Odds constraint

Reduces bias across sensitive groups

SHAP (SHapley Additive Explanations)

Model interpretability

Identifies top risk drivers affecting predictions

🧠 GenAI Model

Mistral LLM (via Ollama)

Generates FCA-style compliance report

Summarizes fairness outcomes

Provides governance recommendations

⚖️ Fairness Metrics

Implemented using Fairlearn:

Equalized Odds Difference

Selection Rate by Group

False Positive Rate (FPR)

False Negative Rate (FNR)

Example Result
Stage	Equalized Odds
Before Mitigation	0.2906 (FAIL)
After Mitigation	0.0183 (PASS)
📊 Explainability

SHAP analysis identifies key decision drivers such as:

co-applicant_credit_type

submission_of_application

credit_type

negative amortization

interest rate spread

These insights support audit and model risk review.

🧩 Tech Stack

Backend

FastAPI

Python

Scikit-learn

Fairlearn

SHAP

GenAI

Ollama

Mistral LLM

Frontend

HTML + CSS

Chart.js dashboard

Data Handling

Pandas

NumPy