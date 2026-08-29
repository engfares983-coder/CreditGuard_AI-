<div align="center">

# 🛡️ CreditGuard AI

### Intelligent End-to-End Credit Risk Assessment Platform

**Machine Learning • FastAPI • Streamlit • MySQL • Docker • RAG • Gemini AI**

<br>

> An end-to-end AI-powered credit risk platform that combines machine learning,
> real-time REST APIs, an interactive dashboard, persistent assessment history,
> document-based knowledge retrieval, and containerized deployment.

<br>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-Database-4479A1?style=for-the-badge&logo=mysql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)

<br>

**Developed by Fares Badran • 26 August 2026**

</div>

---

## 📌 Overview

**CreditGuard AI** is an end-to-end machine learning system designed to assess customer credit risk and estimate the probability of loan default.

The project goes beyond model training by integrating the complete ML application lifecycle:

- Data preprocessing
- Machine learning inference
- Credit risk scoring
- REST API serving
- Interactive web dashboard
- Customer assessment persistence
- Credit policy RAG assistant
- Dockerized multi-service deployment

The goal is to demonstrate how a machine learning model can evolve from an experimental notebook into a complete application architecture.

---

## ✨ Core Features

### 🧠 Machine Learning Risk Engine

CreditGuard AI uses a trained **Logistic Regression** classification model to estimate a customer's probability of default.

The ML workflow includes:

- Missing-value imputation
- Numerical feature scaling
- Categorical feature encoding
- Class imbalance handling using SMOTE
- Hyperparameter tuning
- Probability-based risk assessment
- Persisted preprocessing and model artifacts

---

### ⚡ FastAPI REST Backend

The trained model is exposed through a FastAPI backend that handles:

- Prediction requests
- Input validation
- Feature preprocessing
- Model inference
- Risk classification
- Database persistence
- Assessment history retrieval
- Model and service health information

Interactive API documentation is available through Swagger UI.

---

### 📊 Streamlit Dashboard

The project includes an interactive Streamlit interface for working with the complete system without manually sending API requests.

The dashboard provides an interface for:

- Customer information
- Credit information
- Risk assessment
- Prediction results
- Default probability
- Risk classification
- Previous assessment history
- AI-powered credit policy assistance

---

### 🗄️ MySQL Persistence

Credit assessments can be persisted in MySQL.

Stored assessment information includes fields such as:

- Customer name
- Date of birth
- Customer ID
- Nationality
- Default probability
- Prediction
- Risk level
- Assessment timestamp

This allows CreditGuard AI to behave like an application rather than a stateless prediction script.

---

### 🤖 AI / RAG Knowledge Assistant

CreditGuard AI also includes a Retrieval-Augmented Generation component backed by a credit-risk policy knowledge base.

The RAG layer is designed to answer policy-related questions by retrieving relevant information from the knowledge base before generating an answer.

Example questions include:

> What factors are considered when assessing credit risk?

> What is considered a high credit risk?

> How should a high-risk loan application be handled?

> What are the credit approval rules?

This separates two types of intelligence inside the platform:

**Predictive AI** → estimates credit/default risk.

**Generative AI + RAG** → answers questions about credit policy and procedures.

---

### 🐳 Dockerized Architecture

The application is containerized using Docker and orchestrated with Docker Compose.

The stack contains three main services:

| Service | Purpose | Port |
|---|---|---:|
| `creditguard_streamlit` | Interactive frontend | `8501` |
| `creditguard_api` | FastAPI backend | `8000` |
| `creditguard_mysql` | MySQL database | `3307 → 3306` |

This provides an isolated and reproducible environment for the complete application stack.

---

# 🏗️ System Architecture

```text
                         ┌──────────────────────────┐
                         │      CREDITGUARD AI      │
                         │                          │
                         │   Streamlit Dashboard    │
                         └────────────┬─────────────┘
                                      │
                                      │ HTTP / JSON
                                      ▼
                         ┌──────────────────────────┐
                         │         FastAPI          │
                         │      REST Backend        │
                         └───────┬─────────┬────────┘
                                 │         │
                     Prediction  │         │ Persistence
                                 ▼         ▼
                    ┌────────────────┐   ┌────────────────┐
                    │   ML ENGINE    │   │     MySQL      │
                    │                │   │                │
                    │ Logistic       │   │ Assessment     │
                    │ Regression     │   │ History        │
                    └───────┬────────┘   └────────────────┘
                            │
                            ▼
                    ┌────────────────┐
                    │ Risk Decision  │
                    │                │
                    │ LOW / MEDIUM / │
                    │ HIGH           │
                    └────────────────┘


              ┌───────────────────────────────────────┐
              │          AI KNOWLEDGE LAYER           │
              │                                       │
              │ Knowledge Base → Retrieval → Gemini   │
              │                  RAG Assistant         │
              └───────────────────────────────────────┘


              ╔═══════════════════════════════════════╗
              ║              DOCKER COMPOSE           ║
              ║                                       ║
              ║ Streamlit + FastAPI + MySQL Services  ║
              ╚═══════════════════════════════════════╝
```

---

# 🧠 Machine Learning Pipeline

The prediction pipeline follows a structured preprocessing and inference workflow.

```text
Raw Customer Data
        │
        ▼
┌───────────────────────┐
│ Input Validation      │
└──────────┬────────────┘
           │
           ▼
┌───────────────────────┐
│ Missing Value         │
│ Imputation            │
└──────────┬────────────┘
           │
           ├─────────────────────────┐
           ▼                         ▼
┌───────────────────┐       ┌───────────────────┐
│ Numerical Features│       │Categorical Features│
└─────────┬─────────┘       └─────────┬─────────┘
          │                           │
          ▼                           ▼
┌───────────────────┐       ┌───────────────────┐
│ StandardScaler    │       │ OneHotEncoder     │
└─────────┬─────────┘       └─────────┬─────────┘
          │                           │
          └─────────────┬─────────────┘
                        ▼
               ┌──────────────────┐
               │ Prepared Feature │
               │ Vector           │
               └────────┬─────────┘
                        ▼
               ┌──────────────────┐
               │ Logistic         │
               │ Regression       │
               └────────┬─────────┘
                        ▼
               ┌──────────────────┐
               │ Default          │
               │ Probability      │
               └────────┬─────────┘
                        ▼
               ┌──────────────────┐
               │ Credit Risk      │
               │ Classification   │
               └──────────────────┘
```

During training, **SMOTE** is used to help address class imbalance in the training data.

---

## 📈 Model Performance

The Logistic Regression model achieved approximately:

| Metric | Score |
|---|---:|
| Recall | **66.18%** |
| F1 Score | **25.91%** |
| ROC-AUC | **74.32%** |

For credit-risk applications, evaluation should not rely only on accuracy because default datasets can be highly imbalanced.

Metrics such as **Recall**, **F1 Score**, **ROC-AUC**, and the **Confusion Matrix** provide more useful information about model behavior.

> **Important:** This project is an educational/portfolio implementation and is not intended to make real-world lending decisions without further validation, governance, fairness testing, calibration, and regulatory review.

---

# ⚠️ Risk Classification

The application converts the predicted probability into a human-readable risk category.

| Default Probability | Risk Level |
|---:|---|
| `< 40%` | 🟢 LOW |
| `40% – <70%` | 🟡 MEDIUM |
| `≥ 70%` | 🔴 HIGH |

This makes the raw model probability easier to interpret inside the dashboard.

---

# 📂 Project Structure

```text
credit_risk_api/
│
├── app.py
│   └── Streamlit application
│
├── main.py
│   └── FastAPI backend
│
├── logistic_regression_model.pkl
│   └── Trained Logistic Regression model
│
├── numerical_features.pkl
├── categorical_features.pkl
│   └── Feature definitions
│
├── num_imputer.pkl
├── cat_imputer.pkl
│   └── Missing-value preprocessing
│
├── scaler.pkl
│   └── Numerical feature scaler
│
├── encoder.pkl
│   └── Categorical feature encoder
│
├── Dockerfile
│   └── Application container configuration
│
├── docker-compose.yml
│   └── Multi-container orchestration
│
├── requirements.txt
│   └── Python dependencies
│
├── .dockerignore
│
├── Screenshot 2026-07-08 025127.png
│
├── CHAT/
│   ├── CHAT.PY
│   ├── credit_risk_loan_policy_knowledge_base.docx
│   ├── .gitignore
│   └── .env
│
└── README.md
```

> `.env` files containing passwords or API keys must never be committed to a public repository.

---

# 🔬 Model Artifacts

Instead of performing model training every time the API starts, CreditGuard AI loads previously trained artifacts.

```text
logistic_regression_model.pkl
        │
        ├── num_imputer.pkl
        ├── cat_imputer.pkl
        ├── scaler.pkl
        ├── encoder.pkl
        ├── numerical_features.pkl
        └── categorical_features.pkl
```

This keeps inference separate from training and allows the API to start with the trained model ready for prediction.

---

# 🌐 REST API

## Health Check

```http
GET /health
```

Used to inspect the status of the API and its dependencies.

---

## Credit Risk Prediction

```http
POST /predict
```

The endpoint:

1. Receives customer features.
2. Validates the request.
3. Applies preprocessing.
4. Runs model inference.
5. Calculates default probability.
6. Determines the risk level.
7. Stores assessment information when applicable.
8. Returns the prediction to the client.

---

## Assessment History

```http
GET /assessments
```

Retrieves previous credit-risk assessments stored in MySQL.

---

## Model Information

```http
GET /model-info
```

Provides information about the loaded machine learning components.

---

# 🚀 Quick Start

## Prerequisites

For the Docker-based setup, install:

- Git
- Docker Desktop

Make sure Docker Desktop is running before starting the stack.

---

## 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd credit_risk_api
```

---

## 2. Configure Environment Variables

Create the required `.env` configuration locally.

Never publish real:

- Database passwords
- Gemini API keys
- Secret tokens
- Credentials

For a public repository, provide a safe template such as:

```text
.env.example
```

Example structure:

```env
DB_HOST=mysql
DB_PORT=3306
DB_NAME=credit_risk_db
DB_USER=root
DB_PASSWORD=your_password_here

GEMINI_API_KEY=your_api_key_here
```

---

## 3. Start CreditGuard AI

```bash
docker compose up --build
```

Or start it in detached mode:

```bash
docker compose up -d
```

Docker Compose starts the application services required by the platform.

---

# 🔗 Local Services

Once the containers are running:

| Application | Address |
|---|---|
| 📊 CreditGuard Dashboard | `http://localhost:8501` |
| ⚡ FastAPI | `http://localhost:8000` |
| 📚 Swagger API Docs | `http://localhost:8000/docs` |
| 🗄️ MySQL Host Port | `localhost:3307` |

---

# 🐳 Docker Services

Check running containers:

```bash
docker ps
```

Expected services:

```text
creditguard_streamlit
creditguard_api
creditguard_mysql
```

Stop the complete stack:

```bash
docker compose down
```

Restart:

```bash
docker compose up -d
```

Rebuild after dependency or Docker configuration changes:

```bash
docker compose up --build
```

---

# 💾 Database Layer

CreditGuard AI uses MySQL to persist prediction results.

Conceptually, an assessment record contains:

```text
Assessment
│
├── Customer Information
│   ├── Name
│   ├── Date of Birth
│   ├── Customer ID
│   └── Nationality
│
├── ML Result
│   ├── Default Probability
│   ├── Prediction
│   └── Risk Level
│
└── Timestamp
```

This enables historical assessment retrieval instead of losing predictions after each request.

---

# 🤖 RAG Architecture

The knowledge assistant follows a Retrieval-Augmented Generation workflow.

```text
User Question
      │
      ▼
┌─────────────────────┐
│ Credit Policy       │
│ Knowledge Base      │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Semantic Retrieval  │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Relevant Context    │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Gemini              │
│ Generation Layer    │
└──────────┬──────────┘
           │
           ▼
   Grounded Answer
```

The current knowledge assistant focuses on the supplied credit-policy knowledge base.

Questions about live customer assessment history belong to the database layer rather than the policy knowledge base.

---

# 🧪 API Testing

FastAPI automatically exposes interactive Swagger documentation.

Start the project and visit:

```text
http://localhost:8000/docs
```

From Swagger UI you can test endpoints such as:

```text
GET  /health
GET  /model-info
POST /predict
GET  /assessments
```

without requiring an external API testing application.

---

# 🔐 Security

Sensitive configuration should never be committed to Git.

The repository should exclude:

```gitignore
.env
*.env
__pycache__/
*.pyc
.venv/
venv/
```

If an API key or password is accidentally pushed to a public repository, it should be considered compromised and rotated.

---

# 🛡️ Responsible AI

Credit risk is a high-impact financial domain.

A production lending system requires significantly more controls than a portfolio ML application, including:

- Bias and fairness evaluation
- Explainability
- Probability calibration
- Data quality monitoring
- Model drift detection
- Audit trails
- Access control
- Model versioning
- Human review
- Security controls
- Regulatory and legal review

CreditGuard AI should therefore be treated as an **educational and portfolio project**, not a production lending decision engine.

---

# 🗺️ Roadmap

Potential future improvements include:

- [ ] Cloud deployment
- [ ] CI/CD pipeline
- [ ] Automated model testing
- [ ] Model registry and versioning
- [ ] SHAP-based explainability
- [ ] Authentication and authorization
- [ ] Role-based access control
- [ ] Advanced monitoring
- [ ] Data/model drift detection
- [ ] Automated retraining pipeline
- [ ] Database migrations
- [ ] Hybrid RAG + database assistant
- [ ] Production secrets management
- [ ] HTTPS and custom domain

---

# 💡 What This Project Demonstrates

CreditGuard AI demonstrates practical experience across multiple areas of machine learning engineering:

```text
Machine Learning
      +
Data Preprocessing
      +
Model Evaluation
      +
REST API Development
      +
Frontend Development
      +
SQL Database Integration
      +
Generative AI / RAG
      +
Containerization
      +
End-to-End System Integration
```

The project demonstrates the transition from:

> **“I trained a machine learning model.”**

to:

> **“I built an application around a machine learning model.”**

---

# 🧰 Technology Stack

| Layer | Technology |
|---|---|
| Programming | Python |
| Data Processing | Pandas / NumPy |
| Machine Learning | scikit-learn |
| Imbalanced Learning | SMOTE |
| Backend | FastAPI |
| Validation | Pydantic |
| Frontend | Streamlit |
| Database | MySQL |
| Generative AI | Gemini |
| Knowledge Assistant | RAG |
| API Server | Uvicorn |
| Containerization | Docker |
| Orchestration | Docker Compose |
| Version Control | Git / GitHub |

---

# 📸 Screenshots

Add screenshots of the running application here before publishing the repository.

Recommended screenshots:

### CreditGuard AI Dashboard

<!--
![CreditGuard AI Dashboard](docs/images/dashboard.png)
-->

### Credit Risk Prediction

<!--
![Prediction Result](docs/images/prediction.png)
-->

### RAG Knowledge Assistant

<!--
![RAG Assistant](docs/images/rag-assistant.png)
-->

### FastAPI Swagger Documentation

<!--
![FastAPI Swagger](docs/images/swagger.png)
-->

### Docker Services

<!--
![Docker Containers](docs/images/docker.png)
-->

---

# ⚙️ Development Notes

If running individual components outside Docker, ensure their required dependencies and environment variables are configured correctly.

For the complete application, Docker Compose is the recommended local startup method:

```bash
docker compose up -d
```

Check status:

```bash
docker compose ps
```

View logs:

```bash
docker compose logs
```

---

# ⚖️ Disclaimer

CreditGuard AI is developed for **educational, demonstration, and portfolio purposes**.

The model, risk thresholds, generated responses, and policy knowledge base should not be interpreted as financial advice or used as the sole basis for real lending, underwriting, or credit approval decisions.

---

# 👨‍💻 Author

<div align="center">

## Fares Badran

**Machine Learning & AI Developer**

CreditGuard AI  
End-to-End Machine Learning Project

**Project Date: 26 August 2026**

<br>

*Built as a practical exploration of Machine Learning Engineering, APIs, databases, Generative AI, and containerized application development.*

</div>

---

<div align="center">

### ⭐ If you find CreditGuard AI interesting, consider starring the repository.

**Built with Python • FastAPI • Streamlit • MySQL • Docker • Machine Learning • RAG**

</div>