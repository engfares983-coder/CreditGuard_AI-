# ============================================================
# CREDITGUARD AI - FASTAPI BACKEND
# Fares Badran
# Project Date: 26/08/2026
# ============================================================

from pathlib import Path
from datetime import date
from contextlib import asynccontextmanager

import os
import time
import joblib
import numpy as np
import pandas as pd
import mysql.connector

from scipy import sparse
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
CHAT_DIR = BASE_DIR / "CHAT"
ENV_PATH = CHAT_DIR / ".env"


# ============================================================
# ENV
# ============================================================

# مهم:
# Docker environment variables لها الأولوية
# .env يستخدم فقط كـ fallback
load_dotenv(
    ENV_PATH,
    override=False
)


# ============================================================
# DATABASE CONFIG
# ============================================================

DB_CONFIG = {
    "host": os.getenv(
        "DB_HOST",
        "localhost"
    ),

    "port": int(
        os.getenv(
            "DB_PORT",
            "3306"
        )
    ),

    "user": os.getenv(
        "DB_USER",
        "root"
    ),

    "password": os.getenv(
        "DB_PASSWORD",
        ""
    ),

    "database": os.getenv(
        "DB_NAME",
        "credit_risk_db"
    ),

    "connection_timeout": 10,
}


# ============================================================
# MODEL PATHS
# ============================================================

MODEL_PATH = (
    BASE_DIR
    / "logistic_regression_model.pkl"
)

NUM_IMPUTER_PATH = (
    BASE_DIR
    / "num_imputer.pkl"
)

CAT_IMPUTER_PATH = (
    BASE_DIR
    / "cat_imputer.pkl"
)

SCALER_PATH = (
    BASE_DIR
    / "scaler.pkl"
)

ENCODER_PATH = (
    BASE_DIR
    / "encoder.pkl"
)

NUMERICAL_FEATURES_PATH = (
    BASE_DIR
    / "numerical_features.pkl"
)

CATEGORICAL_FEATURES_PATH = (
    BASE_DIR
    / "categorical_features.pkl"
)


# ============================================================
# GLOBAL ML OBJECTS
# ============================================================

model = None
num_imputer = None
cat_imputer = None
scaler = None
encoder = None

numerical_features = []
categorical_features = []


# ============================================================
# FILE CHECK
# ============================================================

def require_file(path, label):

    if not path.exists():

        raise FileNotFoundError(
            f"{label} not found: {path}"
        )


# ============================================================
# LOAD ML ARTIFACTS
# ============================================================

def load_ml_artifacts():

    global model
    global num_imputer
    global cat_imputer
    global scaler
    global encoder
    global numerical_features
    global categorical_features


    required_files = [
        (
            MODEL_PATH,
            "ML model"
        ),
        (
            NUM_IMPUTER_PATH,
            "Numerical imputer"
        ),
        (
            CAT_IMPUTER_PATH,
            "Categorical imputer"
        ),
        (
            SCALER_PATH,
            "Scaler"
        ),
        (
            ENCODER_PATH,
            "Encoder"
        ),
        (
            NUMERICAL_FEATURES_PATH,
            "Numerical features"
        ),
        (
            CATEGORICAL_FEATURES_PATH,
            "Categorical features"
        ),
    ]


    for path, label in required_files:

        require_file(
            path,
            label
        )


    model = joblib.load(
        MODEL_PATH
    )

    num_imputer = joblib.load(
        NUM_IMPUTER_PATH
    )

    cat_imputer = joblib.load(
        CAT_IMPUTER_PATH
    )

    scaler = joblib.load(
        SCALER_PATH
    )

    encoder = joblib.load(
        ENCODER_PATH
    )

    numerical_features = list(
        joblib.load(
            NUMERICAL_FEATURES_PATH
        )
    )

    categorical_features = list(
        joblib.load(
            CATEGORICAL_FEATURES_PATH
        )
    )


    print("=" * 60)
    print(
        "CreditGuard ML artifacts loaded successfully."
    )
    print(
        f"Model: {MODEL_PATH.name}"
    )
    print(
        f"Numerical features: "
        f"{len(numerical_features)}"
    )
    print(
        f"Categorical features: "
        f"{len(categorical_features)}"
    )
    print("=" * 60)


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_db_connection():

    return mysql.connector.connect(
        **DB_CONFIG
    )


# ============================================================
# INITIALIZE DATABASE
# ============================================================

def initialize_database(
    retries=30,
    delay=2
):

    """
    Wait for MySQL if necessary and automatically
    create the assessments table.
    """

    last_error = None


    for attempt in range(
        1,
        retries + 1
    ):

        connection = None
        cursor = None

        try:

            connection = (
                get_db_connection()
            )

            cursor = (
                connection.cursor()
            )


            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS assessments
                (
                    id INT AUTO_INCREMENT PRIMARY KEY,

                    customer_name VARCHAR(150),

                    customer_dob DATE,

                    customer_id VARCHAR(100),

                    nationality VARCHAR(100),

                    default_probability FLOAT,

                    prediction INT,

                    risk_level VARCHAR(20),

                    created_at TIMESTAMP
                        DEFAULT CURRENT_TIMESTAMP
                )
                """
            )


            connection.commit()


            print(
                "=" * 60
            )

            print(
                "MySQL connected successfully."
            )

            print(
                "Database:",
                DB_CONFIG[
                    "database"
                ]
            )

            print(
                "Table assessments is ready."
            )

            print(
                "=" * 60
            )


            return


        except Exception as e:

            last_error = e

            print(
                f"MySQL connection attempt "
                f"{attempt}/{retries} failed: {e}"
            )


            if attempt < retries:

                time.sleep(
                    delay
                )


        finally:

            if cursor:

                try:
                    cursor.close()
                except Exception:
                    pass


            if (
                connection
                and connection.is_connected()
            ):

                try:
                    connection.close()
                except Exception:
                    pass


    raise RuntimeError(
        "Could not initialize MySQL database. "
        f"Last error: {last_error}"
    )


# ============================================================
# DATABASE HEALTH
# ============================================================

def test_database():

    connection = None
    cursor = None

    try:

        connection = (
            get_db_connection()
        )

        cursor = (
            connection.cursor()
        )


        cursor.execute(
            "SELECT DATABASE();"
        )

        database_result = (
            cursor.fetchone()
        )


        cursor.execute(
            """
            SHOW TABLES
            LIKE 'assessments'
            """
        )

        table_result = (
            cursor.fetchone()
        )


        return {
            "connected": True,

            "host":
                DB_CONFIG[
                    "host"
                ],

            "port":
                DB_CONFIG[
                    "port"
                ],

            "database":
                (
                    database_result[0]
                    if database_result
                    else None
                ),

            "assessments_table":
                table_result
                is not None
        }


    except Exception as e:

        return {
            "connected": False,
            "error": str(e)
        }


    finally:

        if cursor:

            try:
                cursor.close()
            except Exception:
                pass


        if (
            connection
            and connection.is_connected()
        ):

            try:
                connection.close()
            except Exception:
                pass


# ============================================================
# FASTAPI LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    # --------------------------------------------------------
    # ML
    # --------------------------------------------------------

    try:

        load_ml_artifacts()

    except Exception as e:

        print(
            "=" * 60
        )

        print(
            "ML ARTIFACT LOAD ERROR"
        )

        print(
            str(e)
        )

        print(
            "=" * 60
        )


    # --------------------------------------------------------
    # MYSQL
    # --------------------------------------------------------

    try:

        initialize_database()

    except Exception as e:

        print(
            "=" * 60
        )

        print(
            "DATABASE INITIALIZATION ERROR"
        )

        print(
            str(e)
        )

        print(
            "=" * 60
        )


    yield


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="CreditGuard AI API",

    version="3.0.0",

    description=(
        "Credit Risk Prediction API "
        "- Fares Badran"
    ),

    lifespan=lifespan
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,

    allow_origins=[
        "*"
    ],

    allow_credentials=True,

    allow_methods=[
        "*"
    ],

    allow_headers=[
        "*"
    ]
)


# ============================================================
# REQUEST
# ============================================================

class PredictionRequest(BaseModel):
    features: dict
    customer_name: str | None = None
    customer_dob: date | None = None
    customer_id: str | None = None
    nationality: str | None = None
# ============================================================
# BUILD INPUT
# ============================================================

def build_input_dataframe(
    features
):

    all_features = (
        numerical_features
        + categorical_features
    )


    row = {}


    for feature in all_features:

        if feature in features:

            row[
                feature
            ] = features[
                feature
            ]

        else:

            row[
                feature
            ] = np.nan


    return pd.DataFrame(
        [row]
    )


# ============================================================
# PREPROCESS
# ============================================================

def preprocess_features(
    features
):

    if model is None:

        raise RuntimeError(
            "ML model is not loaded."
        )


    if num_imputer is None:

        raise RuntimeError(
            "Numerical imputer is not loaded."
        )


    if cat_imputer is None:

        raise RuntimeError(
            "Categorical imputer is not loaded."
        )


    if scaler is None:

        raise RuntimeError(
            "Scaler is not loaded."
        )


    if encoder is None:

        raise RuntimeError(
            "Encoder is not loaded."
        )


    dataframe = (
        build_input_dataframe(
            features
        )
    )


    # ========================================================
    # NUMERICAL
    # ========================================================

    if numerical_features:

        numerical_data = (
            dataframe[
                numerical_features
            ].copy()
        )


        numerical_imputed = (
            num_imputer.transform(
                numerical_data
            )
        )


        numerical_scaled = (
            scaler.transform(
                numerical_imputed
            )
        )


    else:

        numerical_scaled = (
            np.empty(
                (
                    len(dataframe),
                    0
                )
            )
        )


    # ========================================================
    # CATEGORICAL
    # ========================================================

    if categorical_features:

        categorical_data = (
            dataframe[
                categorical_features
            ].copy()
        )


        categorical_imputed = (
            cat_imputer.transform(
                categorical_data
            )
        )


        categorical_encoded = (
            encoder.transform(
                categorical_imputed
            )
        )


    else:

        categorical_encoded = (
            np.empty(
                (
                    len(dataframe),
                    0
                )
            )
        )


    # ========================================================
    # MERGE
    # ========================================================

    if sparse.issparse(
        categorical_encoded
    ):

        numerical_sparse = (
            sparse.csr_matrix(
                numerical_scaled
            )
        )


        processed = (
            sparse.hstack(
                [
                    numerical_sparse,
                    categorical_encoded
                ],
                format="csr"
            )
        )


    else:

        processed = (
            np.hstack(
                [
                    np.asarray(
                        numerical_scaled
                    ),

                    np.asarray(
                        categorical_encoded
                    )
                ]
            )
        )


    return processed


# ============================================================
# RUN PREDICTION
# ============================================================

def run_prediction(
    features
):

    processed = (
        preprocess_features(
            features
        )
    )


    # ========================================================
    # FEATURE COUNT CHECK
    # ========================================================

    if hasattr(
        model,
        "n_features_in_"
    ):

        expected = int(
            model.n_features_in_
        )

        actual = int(
            processed.shape[1]
        )


        if expected != actual:

            raise ValueError(
                "Model feature count mismatch. "
                f"Model expects {expected} "
                f"features, but preprocessing "
                f"produced {actual}."
            )


    # ========================================================
    # PREDICTION
    # ========================================================

    prediction = int(
        model.predict(
            processed
        )[0]
    )


    # ========================================================
    # PROBABILITY
    # ========================================================

    if hasattr(
        model,
        "predict_proba"
    ):

        probabilities = (
            model.predict_proba(
                processed
            )[0]
        )


        if len(
            probabilities
        ) >= 2:

            probability = float(
                probabilities[1]
            )

        else:

            probability = float(
                probabilities[0]
            )


    else:

        probability = float(
            prediction
        )


    return (
        prediction,
        probability
    )


# ============================================================
# SAVE ASSESSMENT
# ============================================================

def save_assessment(
    customer_name,
    customer_dob,
    customer_id,
    nationality,
    default_probability,
    prediction,
    risk_level
):

    connection = None
    cursor = None


    try:

        connection = (
            get_db_connection()
        )

        cursor = (
            connection.cursor()
        )


        # Extra protection:
        # creates the table if it was deleted
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS assessments
            (
                id INT AUTO_INCREMENT PRIMARY KEY,

                customer_name VARCHAR(150),

                customer_dob DATE,

                customer_id VARCHAR(100),

                nationality VARCHAR(100),

                default_probability FLOAT,

                prediction INT,

                risk_level VARCHAR(20),

                created_at TIMESTAMP
                    DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


        sql = """
            INSERT INTO assessments
            (
                customer_name,
                customer_dob,
                customer_id,
                nationality,
                default_probability,
                prediction,
                risk_level
            )
            VALUES
            (
                %s,
                %s,
                %s,
                %s,
                %s,
                %s,
                %s
            )
        """


        values = (
            customer_name,

            customer_dob,

            customer_id,

            nationality,

            float(
                default_probability
            ),

            int(
                prediction
            ),

            risk_level
        )


        cursor.execute(
            sql,
            values
        )


        connection.commit()


        assessment_id = (
            cursor.lastrowid
        )


        print(
            f"Assessment saved "
            f"successfully: "
            f"#{assessment_id}"
        )


        return assessment_id


    except Exception:

        if connection:

            try:
                connection.rollback()
            except Exception:
                pass

        raise


    finally:

        if cursor:

            try:
                cursor.close()
            except Exception:
                pass


        if (
            connection
            and connection.is_connected()
        ):

            try:
                connection.close()
            except Exception:
                pass


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {
        "project":
            "CreditGuard AI",

        "developer":
            "Fares Badran",

        "project_date":
            "26/08/2026",

        "status":
            "running"
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():

    return {
        "api":
            "online",

        "model_loaded":
            model is not None,

        "num_imputer_loaded":
            num_imputer is not None,

        "cat_imputer_loaded":
            cat_imputer is not None,

        "scaler_loaded":
            scaler is not None,

        "encoder_loaded":
            encoder is not None,

        "numerical_feature_count":
            len(
                numerical_features
            ),

        "categorical_feature_count":
            len(
                categorical_features
            ),

        "database":
            test_database()
    }


# ============================================================
# MODEL INFO
# ============================================================

@app.get("/model-info")
def model_info():

    return {
        "model_file":
            MODEL_PATH.name,

        "model_exists":
            MODEL_PATH.exists(),

        "model_loaded":
            model is not None,

        "numerical_features":
            numerical_features,

        "categorical_features":
            categorical_features,

        "expected_model_features":
            (
                int(
                    model.n_features_in_
                )

                if (
                    model is not None
                    and hasattr(
                        model,
                        "n_features_in_"
                    )
                )

                else None
            )
    }


# ============================================================
# PREDICT
# ============================================================

@app.post("/predict")
def predict(
    request: PredictionRequest
):

    try:

        # ====================================================
        # ML
        # ====================================================

        prediction, probability = (
            run_prediction(
                request.features
            )
        )


        # ====================================================
        # RISK LEVEL
        # ====================================================

        if probability < 0.40:

            risk_level = "LOW"

        elif probability < 0.70:

            risk_level = "MEDIUM"

        else:

            risk_level = "HIGH"


        # ====================================================
        # MYSQL
        # ====================================================

        assessment_id = (
            save_assessment(
                customer_name=(
                    request.customer_name
                ),

                customer_dob=(
                    request.customer_dob
                ),

                customer_id=(
                    request.customer_id
                ),

                nationality=(
                    request.nationality
                ),

                default_probability=(
                    probability
                ),

                prediction=(
                    prediction
                ),

                risk_level=(
                    risk_level
                )
            )
        )


        # ====================================================
        # RESPONSE
        # ====================================================

        return {
            "assessment_id":
                assessment_id,

            "prediction":
                prediction,

            "default_probability":
                probability,

            "risk_level":
                risk_level,

            "saved_to_database":
                True
        }


    except Exception as e:

        print(
            f"Prediction error: {e}"
        )


        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ============================================================
# HISTORY
# ============================================================

@app.get("/assessments")
def get_assessments():

    connection = None
    cursor = None


    try:

        connection = (
            get_db_connection()
        )

        cursor = (
            connection.cursor(
                dictionary=True
            )
        )


        cursor.execute(
            """
            SELECT
                id,
                customer_name,
                customer_dob,
                customer_id,
                nationality,
                default_probability,
                prediction,
                risk_level,
                created_at
            FROM assessments
            ORDER BY
                created_at DESC,
                id DESC
            LIMIT 100
            """
        )


        rows = (
            cursor.fetchall()
        )


        for row in rows:

            if row.get(
                "customer_dob"
            ):

                row[
                    "customer_dob"
                ] = (
                    row[
                        "customer_dob"
                    ].strftime(
                        "%d/%m/%Y"
                    )
                )


            if row.get(
                "created_at"
            ):

                row[
                    "created_at"
                ] = (
                    row[
                        "created_at"
                    ].strftime(
                        "%d/%m/%Y %H:%M:%S"
                    )
                )


        return {
            "count":
                len(rows),

            "assessments":
                rows
        }


    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


    finally:

        if cursor:

            try:
                cursor.close()
            except Exception:
                pass


        if (
            connection
            and connection.is_connected()
        ):

            try:
                connection.close()
            except Exception:
                pass