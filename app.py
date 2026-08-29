# ============================================================
# CREDITGUARD AI
# Developed by Fares Badran
# Project Date: 26/08/2026
# ============================================================

import os
import re
import json
import html
from io import BytesIO
from pathlib import Path
from datetime import datetime, date

import cv2
import numpy as np
import requests
import streamlit as st
import pytesseract

from PIL import Image
from dotenv import load_dotenv
from docx import Document
from sklearn.metrics.pairwise import cosine_similarity

from google import genai
from google.genai import types


# ============================================================
# PROJECT CONFIG
# ============================================================

PROJECT_NAME = "CreditGuard AI"
DEVELOPER_NAME = "Fares Badran"
PROJECT_DATE = "26/08/2026"

BASE_DIR = Path(__file__).resolve().parent

CHAT_DIR = BASE_DIR / "CHAT"

ENV_PATH = CHAT_DIR / ".env"

KNOWLEDGE_BASE_PATH = (
    CHAT_DIR
    / "credit_risk_loan_policy_knowledge_base.docx"
)

PROFILE_IMAGE_PATH = (
    BASE_DIR
    / "Screenshot 2026-07-08 025127.png"
)

FASTAPI_BASE_URL = os.getenv(
    "FASTAPI_BASE_URL",
    "http://127.0.0.1:8000"
)

FASTAPI_PREDICT_URL = (
    f"{FASTAPI_BASE_URL}/predict"
)

FASTAPI_HISTORY_URL = (
    f"{FASTAPI_BASE_URL}/assessments"
)

FASTAPI_HEALTH_URL = (
    f"{FASTAPI_BASE_URL}/health"
)

EMBEDDING_MODEL = (
    "gemini-embedding-001"
)

GENERATION_MODEL = (
    "gemini-2.5-flash"
)


# ============================================================
# TESSERACT
# ============================================================

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# ============================================================
# STREAMLIT CONFIG
# ============================================================

st.set_page_config(
    page_title=PROJECT_NAME,
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# ENVIRONMENT VARIABLES
# ============================================================

load_dotenv(
    ENV_PATH,
    override=True
)

GEMINI_API_KEY = (
    os.getenv("GEMINI_API_KEY")
    or os.getenv("API_KEY_GIM")
)


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
<style>

:root {

    --bg: #020617;
    --panel: #07111f;
    --panel2: #0b172a;

    --text: #f8fafc;
    --muted: #8294ae;

    --blue: #3b82f6;
    --cyan: #06b6d4;
    --purple: #8b5cf6;
    --pink: #d946ef;

    --green: #22e58b;
    --yellow: #facc15;
    --red: #fb4b67;

    --border:
        rgba(129,140,248,0.16);
}


/* ==========================================================
   APP
   ========================================================== */

.stApp {

    background:

        radial-gradient(
            circle at 100% 0%,
            rgba(126,34,206,0.17),
            transparent 26%
        ),

        radial-gradient(
            circle at 0% 100%,
            rgba(37,99,235,0.13),
            transparent 28%
        ),

        linear-gradient(
            145deg,
            #020617,
            #030914,
            #06111f
        );

    color: var(--text);
}


.block-container {

    max-width: 1500px;

    padding-top: 1.5rem;

    padding-bottom: 4rem;
}


/* ==========================================================
   SIDEBAR
   ========================================================== */

section[data-testid="stSidebar"] {

    background:

        radial-gradient(
            circle at 50% 100%,
            rgba(109,40,217,0.12),
            transparent 35%
        ),

        linear-gradient(
            180deg,
            #030813,
            #07111f,
            #030813
        );

    border-right:
        1px solid rgba(124,58,237,0.17);
}


section[data-testid="stSidebar"] img {

    border-radius: 50% !important;

    border:
        3px solid rgba(168,85,247,0.7);

    padding: 3px;

    box-shadow:

        0 0 28px
        rgba(139,92,246,0.38),

        0 0 60px
        rgba(37,99,235,0.15);
}


/* ==========================================================
   BRAND
   ========================================================== */

.fb-logo {

    width: 94px;

    height: 94px;

    margin:
        12px auto
        10px auto;

    border-radius: 28px;

    display: flex;

    align-items: center;

    justify-content: center;

    font-size: 40px;

    font-weight: 950;

    color: #ffd86f;

    border:
        1px solid
        rgba(255,216,111,0.32);

    background:

        linear-gradient(
            145deg,
            rgba(250,204,21,0.12),
            rgba(109,40,217,0.13)
        );

    box-shadow:

        0 0 40px
        rgba(250,204,21,0.10);
}


.fb-name {

    text-align: center;

    font-size: 23px;

    font-weight: 950;

    letter-spacing: 1px;

    background:

        linear-gradient(
            90deg,
            #ffd36b,
            #ffffff,
            #c084fc
        );

    -webkit-background-clip: text;

    -webkit-text-fill-color: transparent;
}


.fb-sub {

    text-align: center;

    color: #7588a6;

    font-size: 10px;

    letter-spacing: 1.8px;

    margin-top: 5px;
}


.project-date {

    text-align: center;

    color: #637691;

    font-size: 10px;

    letter-spacing: 1px;

    margin-top: 7px;

    margin-bottom: 22px;
}


/* ==========================================================
   HEADER
   ========================================================== */

.main-title {

    font-size: 47px;

    font-weight: 950;

    letter-spacing: -2px;

    line-height: 1.05;

    background:

        linear-gradient(
            90deg,
            #ffffff 0%,
            #43a6ff 34%,
            #9861ff 67%,
            #e94cff 100%
        );

    -webkit-background-clip: text;

    -webkit-text-fill-color: transparent;
}


.main-subtitle {

    color: var(--muted);

    font-size: 16px;

    margin-top: 8px;

    margin-bottom: 24px;
}


/* ==========================================================
   PANELS
   ========================================================== */

.cg-panel {

    padding: 22px;

    border-radius: 22px;

    border:
        1px solid var(--border);

    background:

        linear-gradient(
            145deg,
            rgba(9,21,39,0.96),
            rgba(4,12,25,0.97)
        );

    box-shadow:

        0 22px 60px
        rgba(0,0,0,0.25),

        inset 0 1px 0
        rgba(255,255,255,0.025);
}


.cg-panel-title {

    font-size: 18px;

    font-weight: 850;
}


.cg-panel-sub {

    color: var(--muted);

    font-size: 12px;

    margin-top: 3px;
}


/* ==========================================================
   STEPPER
   ========================================================== */

.stepper {

    display: grid;

    grid-template-columns:
        repeat(4, 1fr);

    gap: 6px;

    padding: 20px;

    margin-bottom: 24px;

    border-radius: 22px;

    border:
        1px solid rgba(124,58,237,0.17);

    background:
        rgba(5,14,29,0.82);
}


.step {

    text-align: center;
}


.circle {

    width: 47px;

    height: 47px;

    margin: auto;

    border-radius: 50%;

    display: flex;

    align-items: center;

    justify-content: center;

    font-weight: 900;

    border:
        2px solid
        rgba(59,130,246,0.75);

    color: white;
}


.circle.active {

    background:

        linear-gradient(
            145deg,
            #7c3aed,
            #2563eb
        );

    border-color: #d05cff;

    box-shadow:
        0 0 28px
        rgba(168,85,247,0.40);
}


.circle.done {

    color: #37f49a;

    border-color: #26e98e;

    background:
        rgba(34,197,94,0.12);
}


.step-title {

    font-size: 13px;

    font-weight: 800;

    margin-top: 9px;
}


.step-description {

    font-size: 10px;

    color: var(--muted);

    margin-top: 3px;
}


/* ==========================================================
   FIELDS
   ========================================================== */

.field-row {

    display: flex;

    justify-content:
        space-between;

    align-items: center;

    padding:
        14px 3px;

    border-bottom:
        1px solid
        rgba(126,145,180,0.11);
}


.field-name {

    color: #8ea3c1;

    font-size: 13px;
}


.field-value {

    color: white;

    font-weight: 800;

    font-size: 14px;

    text-align: right;

    max-width: 64%;
}


/* ==========================================================
   BADGES
   ========================================================== */

.confidence {

    display: inline-block;

    padding:
        7px 13px;

    border-radius: 40px;

    color: #32f49d;

    font-size: 11px;

    font-weight: 850;

    background:
        rgba(34,197,94,0.10);

    border:
        1px solid
        rgba(34,197,94,0.25);
}


.badge-purple {

    display: inline-block;

    padding:
        7px 12px;

    border-radius: 40px;

    color: #c084fc;

    font-size: 11px;

    font-weight: 850;

    background:
        rgba(168,85,247,0.10);

    border:
        1px solid
        rgba(168,85,247,0.25);
}


/* ==========================================================
   KPI
   ========================================================== */

.kpi {

    padding: 19px;

    min-height: 122px;

    border-radius: 18px;

    border:
        1px solid
        rgba(126,145,255,0.14);

    background:

        linear-gradient(
            145deg,
            rgba(10,23,43,0.97),
            rgba(5,13,27,0.98)
        );
}


.kpi-label {

    color: var(--muted);

    font-size: 12px;
}


.kpi-value {

    color: white;

    font-size: 25px;

    font-weight: 900;

    margin-top: 6px;
}


.kpi-caption {

    font-size: 10px;

    color: #7085a5;

    margin-top: 5px;
}


/* ==========================================================
   RISK
   ========================================================== */

.risk-card {

    padding: 24px;

    text-align: center;

    border-radius: 22px;

    border:
        1px solid
        rgba(99,102,241,0.18);

    background:

        radial-gradient(
            circle at 50% 36%,
            rgba(139,92,246,0.12),
            transparent 44%
        ),

        linear-gradient(
            145deg,
            rgba(8,18,34,0.98),
            rgba(4,12,25,0.98)
        );
}


.risk-number {

    font-size: 43px;

    font-weight: 950;
}


.risk-low {

    color: #28ec8e;
}


.risk-medium {

    color: #ffd84a;
}


.risk-high {

    color: #ff526c;
}


/* ==========================================================
   HISTORY
   ========================================================== */

.history-low {

    color: #28ec8e;

    font-weight: 850;
}


.history-medium {

    color: #ffd84a;

    font-weight: 850;
}


.history-high {

    color: #ff526c;

    font-weight: 850;
}


/* ==========================================================
   BUTTON
   ========================================================== */

div.stButton > button {

    min-height: 48px;

    border-radius: 13px;

    font-weight: 800;

    border:
        1px solid
        rgba(124,58,237,0.32);

    transition:
        all 0.15s ease;
}


div.stButton > button:hover {

    transform:
        translateY(-2px);

    box-shadow:
        0 14px 32px
        rgba(91,62,255,0.17);
}


/* ==========================================================
   CHAT
   ========================================================== */

div[data-testid="stChatMessage"] {

    border-radius: 18px;

    border:
        1px solid
        rgba(121,132,220,0.13);

    background:
        rgba(8,18,34,0.60);
}


/* ==========================================================
   FOOTER
   ========================================================== */

.cg-footer {

    margin-top: 55px;

    padding-top: 20px;

    border-top:
        1px solid
        rgba(126,145,255,0.10);

    display: flex;

    justify-content:
        space-between;

    color: #657895;

    font-size: 11px;
}


.cg-footer strong {

    color: #c35cff;
}


/* ==========================================================
   CLEAN STREAMLIT
   ========================================================== */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""",
    unsafe_allow_html=True
)


# ============================================================
# SESSION DEFAULTS
# ============================================================

def get_session_defaults():

    return {

        "verified":
            False,

        "ocr_done":
            False,

        "customer_name":
            None,

        "customer_dob":
            None,

        "customer_id":
            None,

        "customer_nationality":
            None,

        "ocr_confidence":
            0.0,

        "ocr_text":
            "",

        "chat_messages":
            [],

        "last_prediction":
            None
    }


for key, value in (
    get_session_defaults().items()
):

    if key not in st.session_state:

        st.session_state[
            key
        ] = value


# ============================================================
# UI HELPERS
# ============================================================

def render_logo():

    if PROFILE_IMAGE_PATH.exists():

        _, center, _ = st.columns(
            [1, 1.5, 1]
        )

        with center:

            st.image(
                str(PROFILE_IMAGE_PATH),
                use_container_width=True
            )

    else:

        st.markdown(
            """
<div class="fb-logo">
FB
</div>
""",
            unsafe_allow_html=True
        )


    st.markdown(
        f"""
<div class="fb-name">
{DEVELOPER_NAME.upper()}
</div>

<div class="fb-sub">
ML ENGINEER · AI CREDIT INTELLIGENCE
</div>

<div class="project-date">
PROJECT RELEASE · {PROJECT_DATE}
</div>
""",
        unsafe_allow_html=True
    )


def render_header(
    title,
    subtitle
):

    st.markdown(
        f"""
<div class="main-title">
{title}
</div>

<div class="main-subtitle">
{subtitle}
</div>
""",
        unsafe_allow_html=True
    )


def render_stepper(
    active_step
):

    steps = [

        (
            1,
            "Identity",
            "OCR & Extract"
        ),

        (
            2,
            "Applicant",
            "Profile"
        ),

        (
            3,
            "Risk Analysis",
            "ML Engine"
        ),

        (
            4,
            "Result",
            "Decision Support"
        )
    ]


    output = (
        '<div class="stepper">'
    )


    for (
        number,
        title,
        description
    ) in steps:

        if number < active_step:

            status = "done"

        elif number == active_step:

            status = "active"

        else:

            status = ""


        output += f"""
<div class="step">

<div class="circle {status}">
{number}
</div>

<div class="step-title">
{title}
</div>

<div class="step-description">
{description}
</div>

</div>
"""


    output += "</div>"


    st.markdown(
        output,
        unsafe_allow_html=True
    )


# ============================================================
# IMAGE → BYTES
# ============================================================

def image_to_png_bytes(
    image
):

    buffer = BytesIO()

    image.convert(
        "RGB"
    ).save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


# ============================================================
# OCR PREPROCESSING
# ============================================================

def preprocess_id_image(
    image
):

    rgb = np.array(
        image.convert("RGB")
    )


    enlarged = cv2.resize(

        rgb,

        None,

        fx=3,

        fy=3,

        interpolation=cv2.INTER_CUBIC
    )


    gray = cv2.cvtColor(

        enlarged,

        cv2.COLOR_RGB2GRAY
    )


    clahe = cv2.createCLAHE(

        clipLimit=2.4,

        tileGridSize=(8, 8)
    )


    enhanced = clahe.apply(
        gray
    )


    denoised = (
        cv2.bilateralFilter(
            enhanced,
            9,
            75,
            75
        )
    )


    otsu = cv2.threshold(

        denoised,

        0,

        255,

        cv2.THRESH_BINARY
        + cv2.THRESH_OTSU

    )[1]


    adaptive = (
        cv2.adaptiveThreshold(

            denoised,

            255,

            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,

            cv2.THRESH_BINARY,

            31,

            10
        )
    )


    return {

        "enhanced":
            enhanced,

        "otsu":
            otsu,

        "adaptive":
            adaptive
    }


# ============================================================
# MULTI-PASS TESSERACT
# ============================================================

def run_tesseract(
    image
):

    variants = (
        preprocess_id_image(
            image
        )
    )


    outputs = []


    configs = [

        "--oem 3 --psm 6",

        "--oem 3 --psm 11",

        "--oem 3 --psm 12"
    ]


    # Original

    try:

        text = (
            pytesseract.image_to_string(

                image,

                lang="ara+eng",

                config="--oem 3 --psm 6"
            )
        )


        if text.strip():

            outputs.append(
                text.strip()
            )


    except Exception:

        pass


    # Enhanced variants

    for processed in (
        variants.values()
    ):

        for config in configs:

            try:

                text = (
                    pytesseract.image_to_string(

                        processed,

                        lang="ara+eng",

                        config=config
                    )
                )


                if text.strip():

                    outputs.append(
                        text.strip()
                    )


            except Exception:

                pass


    unique_outputs = []

    seen = set()


    for text in outputs:

        if text not in seen:

            seen.add(
                text
            )

            unique_outputs.append(
                text
            )


    return (
        "\n\n--- OCR PASS ---\n\n"
        .join(
            unique_outputs
        )
    )


# ============================================================
# GEMINI CLIENT
# ============================================================

@st.cache_resource
def get_gemini_client():

    if not GEMINI_API_KEY:

        raise ValueError(
            "Gemini API key was not found "
            "inside CHAT/.env"
        )


    return genai.Client(
        api_key=GEMINI_API_KEY
    )


# ============================================================
# CLEAN JSON
# ============================================================

def clean_json_response(
    response_text
):

    response_text = (
        response_text.strip()
    )


    response_text = re.sub(
        r"^```json",
        "",
        response_text,
        flags=re.IGNORECASE
    )


    response_text = re.sub(
        r"^```",
        "",
        response_text
    )


    response_text = re.sub(
        r"```$",
        "",
        response_text
    )


    return response_text.strip()


# ============================================================
# GEMINI IDENTITY EXTRACTION
# ============================================================

def extract_identity_with_gemini(
    image,
    ocr_text
):

    client = get_gemini_client()


    image_bytes = (
        image_to_png_bytes(
            image
        )
    )


    image_part = (
        types.Part.from_bytes(

            data=image_bytes,

            mime_type="image/png"
        )
    )


    prompt = f"""
You are an identity document extraction system.

Analyze:

1. The identity card image.
2. The supporting OCR text.

The IMAGE is the primary source.

Extract:

- full_name
- date_of_birth
- id_number
- nationality

Return ONLY valid JSON:

{{
    "full_name": null,
    "date_of_birth": null,
    "id_number": null,
    "nationality": null,
    "confidence": 0
}}

Rules:

1. Never invent information.

2. If a field cannot be clearly determined,
return null.

3. date_of_birth MUST use DD/MM/YYYY.

4. confidence must be between 0 and 100.

5. Do not confuse date of birth with
issue date or expiry date.

6. OCR may contain mistakes.

7. If the image clearly differs from OCR,
trust the image.

RAW OCR:

{ocr_text}
"""


    response = (
        client.models.generate_content(

            model=GENERATION_MODEL,

            contents=[
                prompt,
                image_part
            ],

            config=types.GenerateContentConfig(
                response_mime_type=(
                    "application/json"
                )
            )
        )
    )


    if not response.text:

        raise ValueError(
            "Gemini returned an empty response."
        )


    cleaned = (
        clean_json_response(
            response.text
        )
    )


    return json.loads(
        cleaned
    )


# ============================================================
# FALLBACK NAME
# ============================================================

def fallback_name(
    text
):

    patterns = [

        r"(?:Full Name|Name)"
        r"\s*[:\-]\s*"
        r"([A-Za-z][A-Za-z\s]{4,60})",

        r"(?:الاسم)"
        r"\s*[:\-]?\s*"
        r"([^\n]{4,60})"
    ]


    for pattern in patterns:

        match = re.search(

            pattern,

            text,

            re.IGNORECASE
        )


        if match:

            value = (
                match.group(1)
                .strip()
            )


            value = re.sub(
                r"\s+",
                " ",
                value
            )


            return value


    return None


# ============================================================
# FALLBACK DOB
# ============================================================

def fallback_dob(
    text
):

    patterns = [

        r"(?:DOB|Date of Birth|Birth Date)"
        r"\s*[:\-]?\s*"
        r"(\d{1,2}[\/\-.]\d{1,2}[\/\-.]\d{4})",

        r"(?:تاريخ الميلاد)"
        r"\s*[:\-]?\s*"
        r"(\d{1,2}[\/\-.]\d{1,2}[\/\-.]\d{4})"
    ]


    for pattern in patterns:

        match = re.search(

            pattern,

            text,

            re.IGNORECASE
        )


        if match:

            return (
                match.group(1)
            )


    return None


# ============================================================
# PARSE DOB
# ============================================================

def parse_dob(
    value
):

    if not value:

        return None


    value = (
        str(value)
        .strip()
        .replace(
            "-",
            "/"
        )
        .replace(
            ".",
            "/"
        )
    )


    formats = [

        "%d/%m/%Y",

        "%m/%d/%Y",

        "%Y/%m/%d"
    ]


    for fmt in formats:

        try:

            parsed = (
                datetime.strptime(
                    value,
                    fmt
                )
                .date()
            )


            if (
                1900
                <= parsed.year
                <= date.today().year
            ):

                return parsed


        except ValueError:

            continue


    return None


# ============================================================
# IDENTITY PIPELINE
# ============================================================

def process_identity_card(
    image
):

    raw_ocr = (
        run_tesseract(
            image
        )
    )


    try:

        structured = (
            extract_identity_with_gemini(
                image,
                raw_ocr
            )
        )


    except Exception:

        structured = {

            "full_name":
                fallback_name(
                    raw_ocr
                ),

            "date_of_birth":
                fallback_dob(
                    raw_ocr
                ),

            "id_number":
                None,

            "nationality":
                None,

            "confidence":
                0
        }


    customer_name = (
        structured.get(
            "full_name"
        )
    )


    customer_dob = (
        parse_dob(
            structured.get(
                "date_of_birth"
            )
        )
    )


    customer_id = (
        structured.get(
            "id_number"
        )
    )


    nationality = (
        structured.get(
            "nationality"
        )
    )


    try:

        confidence = float(
            structured.get(
                "confidence",
                0
            )
        )


        confidence = max(
            0,
            min(
                confidence,
                100
            )
        )


    except Exception:

        confidence = 0


    return {

        "name":
            customer_name,

        "dob":
            customer_dob,

        "id_number":
            customer_id,

        "nationality":
            nationality,

        "confidence":
            confidence,

        "raw_ocr":
            raw_ocr
    }


# ============================================================
# KNOWLEDGE BASE
# ============================================================

@st.cache_data
def load_knowledge_base():

    if not (
        KNOWLEDGE_BASE_PATH.exists()
    ):

        raise FileNotFoundError(
            str(
                KNOWLEDGE_BASE_PATH
            )
        )


    document = Document(
        str(
            KNOWLEDGE_BASE_PATH
        )
    )


    sections = []

    current_title = "General"

    current_text = []


    for paragraph in (
        document.paragraphs
    ):

        text = (
            paragraph.text.strip()
        )


        if not text:

            continue


        style_name = (
            paragraph.style.name.lower()

            if paragraph.style

            else ""
        )


        if "heading" in style_name:

            if current_text:

                sections.append(

                    current_title
                    + "\n"
                    + "\n".join(
                        current_text
                    )
                )


                current_text = []


            current_title = text


        else:

            current_text.append(
                text
            )


    if current_text:

        sections.append(

            current_title
            + "\n"
            + "\n".join(
                current_text
            )
        )


    for table in (
        document.tables
    ):

        rows = []


        for row in table.rows:

            row_text = " | ".join(

                cell.text.strip()

                for cell in row.cells

                if cell.text.strip()
            )


            if row_text:

                rows.append(
                    row_text
                )


        if rows:

            sections.append(

                "Policy Table\n"
                + "\n".join(
                    rows
                )
            )


    if not sections:

        raise ValueError(
            "Knowledge base is empty."
        )


    return sections


# ============================================================
# RAG CHUNKS
# ============================================================

@st.cache_data
def build_chunks():

    sections = (
        load_knowledge_base()
    )


    chunks = []


    for section in sections:

        if len(section) <= 950:

            chunks.append(
                section
            )


        else:

            start = 0


            while start < len(section):

                end = start + 900


                chunk = (
                    section[
                        start:end
                    ].strip()
                )


                if chunk:

                    chunks.append(
                        chunk
                    )


                start += 750


    return chunks


# ============================================================
# BUILD RAG INDEX
# ============================================================

@st.cache_resource
def build_rag_index():

    client = (
        get_gemini_client()
    )


    chunks = (
        build_chunks()
    )


    if not chunks:

        raise ValueError(
            "No RAG chunks were created."
        )


    response = (
        client.models.embed_content(

            model=EMBEDDING_MODEL,

            contents=chunks,

            config=types.EmbedContentConfig(

                task_type=(
                    "RETRIEVAL_DOCUMENT"
                ),

                output_dimensionality=768
            )
        )
    )


    matrix = np.array(

        [
            item.values

            for item
            in response.embeddings
        ],

        dtype=np.float32
    )


    return (
        chunks,
        matrix
    )


# ============================================================
# RAG SEARCH
# ============================================================

def retrieve_context(
    question,
    top_k=5
):

    client = (
        get_gemini_client()
    )


    chunks, matrix = (
        build_rag_index()
    )


    response = (
        client.models.embed_content(

            model=EMBEDDING_MODEL,

            contents=question,

            config=types.EmbedContentConfig(

                task_type=(
                    "RETRIEVAL_QUERY"
                ),

                output_dimensionality=768
            )
        )
    )


    query_vector = np.array(

        response
        .embeddings[0]
        .values,

        dtype=np.float32
    )


    scores = (
        cosine_similarity(

            query_vector.reshape(
                1,
                -1
            ),

            matrix

        )[0]
    )


    indexes = (
        scores
        .argsort()[::-1]
        [:top_k]
    )


    results = []


    for index in indexes:

        results.append(
            {
                "text":
                    chunks[index],

                "score":
                    float(
                        scores[index]
                    )
            }
        )


    return results


# ============================================================
# RAG ANSWER
# ============================================================

def ask_rag(
    question
):

    retrieved = (
        retrieve_context(
            question
        )
    )


    if not retrieved:

        return (
            "I could not find that information "
            "in the credit policy knowledge base."
        )


    context = "\n\n".join(

        item["text"]

        for item in retrieved
    )


    prompt = f"""
You are CreditGuard AI,
a professional Credit Policy Assistant.

Answer ONLY using the supplied knowledge base.

Do not invent banking rules or policies.

If the answer is not supported,
say:

"I could not find that information in the
credit policy knowledge base."

Do not make final loan approval decisions.

KNOWLEDGE BASE:

{context}

QUESTION:

{question}

ANSWER:
"""


    client = (
        get_gemini_client()
    )


    response = (
        client.models.generate_content(

            model=GENERATION_MODEL,

            contents=prompt
        )
    )


    if not response.text:

        return (
            "Gemini returned an empty response."
        )


    return response.text


# ============================================================
# FASTAPI HEALTH
# ============================================================

def get_system_health():

    try:

        response = requests.get(
            FASTAPI_HEALTH_URL,
            timeout=5
        )


        if response.status_code == 200:

            return (
                response.json()
            )


    except Exception:

        pass


    return None


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar():

    with st.sidebar:

        render_logo()


        if not st.session_state[
            "verified"
        ]:

            st.caption(
                "Identity verification required"
            )

            return None


        st.success(
            "● IDENTITY VERIFIED"
        )


        st.write(
            f"### "
            f"{st.session_state['customer_name'] or 'Applicant'}"
        )


        if (
            st.session_state[
                "customer_dob"
            ]
        ):

            st.caption(
                "DOB · "
                + st.session_state[
                    "customer_dob"
                ].strftime(
                    "%d / %m / %Y"
                )
            )


        st.divider()


        page = st.radio(

            "Navigation",

            [

                "🏠 Dashboard",

                "🪪 Identity",

                "📊 Risk Analysis",

                "🤖 AI Assistant",

                "🗄️ MySQL History",

                "🧠 Model Intelligence"
            ],

            label_visibility="collapsed"
        )


        st.divider()


        if st.button(
            "↻ New Applicant",
            use_container_width=True
        ):

            defaults = (
                get_session_defaults()
            )


            for key, value in (
                defaults.items()
            ):

                st.session_state[
                    key
                ] = value


            st.rerun()


        return page


# ============================================================
# IDENTITY SCREEN
# ============================================================

if not st.session_state[
    "verified"
]:

    render_header(

        "CreditGuard AI",

        "Advanced AI-Powered Credit Risk Intelligence Platform"
    )


    render_stepper(
        1
    )


    left, right = st.columns(

        [1.15, 1],

        gap="large"
    )


    with left:

        st.markdown(
            """
<div class="cg-panel">

<div class="cg-panel-title">
🪪 Intelligent Identity Scanner
</div>

<div class="cg-panel-sub">
Upload one identity-card image.
CreditGuard automatically extracts applicant data.
</div>

</div>
""",
            unsafe_allow_html=True
        )


        st.write("")


        uploaded_file = (
            st.file_uploader(

                "Upload identity card",

                type=[
                    "jpg",
                    "jpeg",
                    "png"
                ],

                label_visibility="collapsed"
            )
        )


        if uploaded_file:

            identity_image = (
                Image.open(
                    uploaded_file
                )
            )


            st.image(
                identity_image,
                use_container_width=True
            )


            if st.button(

                "✨ AI Scan & Extract",

                type="primary",

                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "CreditGuard AI is reading "
                        "the identity card..."
                    ):

                        identity_result = (
                            process_identity_card(
                                identity_image
                            )
                        )


                    st.session_state[
                        "customer_name"
                    ] = (
                        identity_result[
                            "name"
                        ]
                    )


                    st.session_state[
                        "customer_dob"
                    ] = (
                        identity_result[
                            "dob"
                        ]
                    )


                    st.session_state[
                        "customer_id"
                    ] = (
                        identity_result[
                            "id_number"
                        ]
                    )


                    st.session_state[
                        "customer_nationality"
                    ] = (
                        identity_result[
                            "nationality"
                        ]
                    )


                    st.session_state[
                        "ocr_confidence"
                    ] = (
                        identity_result[
                            "confidence"
                        ]
                    )


                    st.session_state[
                        "ocr_text"
                    ] = (
                        identity_result[
                            "raw_ocr"
                        ]
                    )


                    st.session_state[
                        "ocr_done"
                    ] = True


                    st.rerun()


                except Exception as e:

                    st.error(
                        f"Identity Extraction Error: {e}"
                    )


    with right:

        st.markdown(
            """
<div class="cg-panel">

<div class="cg-panel-title">
✨ Extracted Identity Information
</div>

<div class="cg-panel-sub">
Gemini Vision + OpenCV + Tesseract OCR
</div>

</div>
""",
            unsafe_allow_html=True
        )


        st.write("")


        if not st.session_state[
            "ocr_done"
        ]:

            st.info(
                "Upload an ID card and press "
                "AI Scan & Extract."
            )


        else:

            safe_name = html.escape(
                str(
                    st.session_state[
                        "customer_name"
                    ]
                    or "Not detected"
                )
            )


            if (
                st.session_state[
                    "customer_dob"
                ]
            ):

                safe_dob = (
                    st.session_state[
                        "customer_dob"
                    ]
                    .strftime(
                        "%d / %m / %Y"
                    )
                )


            else:

                safe_dob = (
                    "Not detected"
                )


            safe_id = html.escape(
                str(
                    st.session_state[
                        "customer_id"
                    ]
                    or "Not detected"
                )
            )


            safe_nationality = (
                html.escape(
                    str(
                        st.session_state[
                            "customer_nationality"
                        ]
                        or "Not detected"
                    )
                )
            )


            confidence = float(
                st.session_state[
                    "ocr_confidence"
                ]
                or 0
            )


            st.markdown(
                f"""
<div class="cg-panel">

<span class="confidence">
AI EXTRACTION CONFIDENCE · {confidence:.1f}%
</span>

<br><br>

<div class="field-row">

<span class="field-name">
👤 Full Name
</span>

<span class="field-value">
{safe_name}
</span>

</div>

<div class="field-row">

<span class="field-name">
🎂 Date of Birth
</span>

<span class="field-value">
{safe_dob}
</span>

</div>

<div class="field-row">

<span class="field-name">
🪪 ID Number
</span>

<span class="field-value">
{safe_id}
</span>

</div>

<div class="field-row">

<span class="field-name">
🌍 Nationality
</span>

<span class="field-value">
{safe_nationality}
</span>

</div>

</div>
""",
                unsafe_allow_html=True
            )


            st.write("")


            required_fields_found = (

                bool(
                    st.session_state[
                        "customer_name"
                    ]
                )

                and

                bool(
                    st.session_state[
                        "customer_dob"
                    ]
                )
            )


            if required_fields_found:

                st.success(
                    "✓ Required identity fields "
                    "were extracted successfully."
                )


                if st.button(

                    "Continue to Credit Analysis →",

                    type="primary",

                    use_container_width=True
                ):

                    st.session_state[
                        "verified"
                    ] = True


                    st.rerun()


            else:

                st.warning(
                    "Some required identity fields "
                    "could not be read confidently."
                )


                if st.button(

                    "Approve Manual Review →",

                    use_container_width=True
                ):

                    st.session_state[
                        "verified"
                    ] = True


                    st.rerun()


            with st.expander(
                "🔍 Raw OCR Output"
            ):

                st.text_area(

                    "Raw OCR",

                    st.session_state[
                        "ocr_text"
                    ],

                    height=250,

                    label_visibility="collapsed"
                )


# ============================================================
# MAIN APPLICATION
# ============================================================

else:

    page = (
        render_sidebar()
    )


    # ========================================================
    # DASHBOARD
    # ========================================================

    if page == "🏠 Dashboard":

        render_header(

            "CreditGuard AI",

            "Applicant Intelligence Overview"
        )


        render_stepper(
            2
        )


        health = (
            get_system_health()
        )


        if health:

            st.success(
                "● FASTAPI + ML + DATABASE ONLINE"
            )

        else:

            st.warning(
                "⚠ FastAPI health check unavailable"
            )


        left, right = st.columns(

            [1.1, 1],

            gap="large"
        )


        with left:

            st.markdown(
                """
<div class="cg-panel">

<div class="cg-panel-title">
🛡 Identity Verification
</div>

<div class="cg-panel-sub">
Applicant identity has been processed.
</div>

<br>

<span class="confidence">
✓ VERIFIED
</span>

</div>
""",
                unsafe_allow_html=True
            )


        with right:

            name = html.escape(
                str(
                    st.session_state[
                        "customer_name"
                    ]
                    or "Unknown"
                )
            )


            nationality = html.escape(
                str(
                    st.session_state[
                        "customer_nationality"
                    ]
                    or "Unknown"
                )
            )


            identity_id = html.escape(
                str(
                    st.session_state[
                        "customer_id"
                    ]
                    or "Unknown"
                )
            )


            if (
                st.session_state[
                    "customer_dob"
                ]
            ):

                dob_value = (
                    st.session_state[
                        "customer_dob"
                    ]
                    .strftime(
                        "%d / %m / %Y"
                    )
                )


            else:

                dob_value = (
                    "Unknown"
                )


            st.markdown(
                f"""
<div class="cg-panel">

<div class="field-row">
<span class="field-name">Full Name</span>
<span class="field-value">{name}</span>
</div>

<div class="field-row">
<span class="field-name">Date of Birth</span>
<span class="field-value">{dob_value}</span>
</div>

<div class="field-row">
<span class="field-name">National ID</span>
<span class="field-value">{identity_id}</span>
</div>

<div class="field-row">
<span class="field-name">Nationality</span>
<span class="field-value">{nationality}</span>
</div>

</div>
""",
                unsafe_allow_html=True
            )


        st.write("")


        if (
            st.session_state[
                "last_prediction"
            ]
        ):

            result = (
                st.session_state[
                    "last_prediction"
                ]
            )


            c1, c2, c3 = (
                st.columns(3)
            )


            c1.metric(
                "Default Probability",
                f"{result['probability'] * 100:.2f}%"
            )


            c2.metric(
                "Prediction",
                result[
                    "prediction_text"
                ]
            )


            c3.metric(
                "Risk Level",
                result[
                    "risk_level"
                ]
            )


        else:

            st.info(
                "Open Risk Analysis to generate "
                "the ML assessment."
            )


    # ========================================================
    # IDENTITY
    # ========================================================

    elif page == "🪪 Identity":

        render_header(

            "Identity Intelligence",

            "AI-extracted applicant identity information"
        )


        render_stepper(
            1
        )


        confidence = float(
            st.session_state[
                "ocr_confidence"
            ]
            or 0
        )


        c1, c2 = (
            st.columns(2)
        )


        c1.metric(
            "AI Extraction Confidence",
            f"{confidence:.1f}%"
        )


        c2.metric(
            "Verification Status",
            "VERIFIED"
        )


        st.write("")


        with st.expander(
            "Raw Tesseract OCR"
        ):

            st.text_area(

                "OCR",

                st.session_state[
                    "ocr_text"
                ],

                height=300,

                label_visibility="collapsed"
            )


    # ========================================================
    # RISK ANALYSIS
    # ========================================================

    elif page == "📊 Risk Analysis":

        render_header(

            "AI Risk Assessment",

            "Machine-learning powered default probability estimation"
        )


        render_stepper(
            3
        )


        dob = (
            st.session_state[
                "customer_dob"
            ]
        )


        if dob:

            today = date.today()


            calculated_age = (

                today.year
                - dob.year

                -

                (
                    (
                        today.month,
                        today.day
                    )

                    <

                    (
                        dob.month,
                        dob.day
                    )
                )
            )


        else:

            calculated_age = 35


        st.markdown(
            """
<div class="cg-panel">

<div class="cg-panel-title">
👤 Applicant Financial Profile
</div>

<div class="cg-panel-sub">
Provide the financial features required by the ML model.
</div>

</div>
""",
            unsafe_allow_html=True
        )


        st.write("")


        c1, c2, c3 = (
            st.columns(3)
        )


        with c1:

            age = st.number_input(

                "Age",

                min_value=18,

                max_value=100,

                value=max(
                    18,
                    int(
                        calculated_age
                    )
                )
            )


        with c2:

            gender = st.selectbox(

                "Gender",

                [
                    "M",
                    "F"
                ]
            )


        with c3:

            contract_type = (
                st.selectbox(

                    "Contract Type",

                    [
                        "Cash loans",
                        "Revolving loans"
                    ]
                )
            )


        c1, c2, c3 = (
            st.columns(3)
        )


        with c1:

            income = st.number_input(

                "Annual Income",

                min_value=0.0,

                value=150000.0,

                step=5000.0
            )


        with c2:

            credit = st.number_input(

                "Credit Amount",

                min_value=0.0,

                value=500000.0,

                step=10000.0
            )


        with c3:

            annuity = st.number_input(

                "Annuity Amount",

                min_value=0.0,

                value=25000.0,

                step=1000.0
            )


        st.write("")


        if st.button(

            "⚡ Run CreditGuard Risk Engine",

            type="primary",

            use_container_width=True
        ):

            # =================================================
            # PAYLOAD WITH OCR DATA
            # =================================================

            payload = {

                "features": {

                    "AMT_INCOME_TOTAL":
                        float(
                            income
                        ),

                    "AMT_CREDIT":
                        float(
                            credit
                        ),

                    "AMT_ANNUITY":
                        float(
                            annuity
                        ),

                    "DAYS_BIRTH":
                        float(
                            -(age * 365.25)
                        ),

                    "CODE_GENDER":
                        gender,

                    "NAME_CONTRACT_TYPE":
                        contract_type
                },


                "customer_name":
                    st.session_state.get(
                        "customer_name"
                    ),


                "customer_dob":
                    (
                        st.session_state[
                            "customer_dob"
                        ].isoformat()

                        if st.session_state.get(
                            "customer_dob"
                        )

                        else None
                    ),


                "customer_id":
                    st.session_state.get(
                        "customer_id"
                    ),


                "nationality":
                    st.session_state.get(
                        "customer_nationality"
                    )
            }


            try:

                with st.spinner(
                    "Running ML inference and "
                    "saving assessment to MySQL..."
                ):

                    response = (
                        requests.post(

                            FASTAPI_PREDICT_URL,

                            json=payload,

                            timeout=30
                        )
                    )


                if (
                    response.status_code
                    != 200
                ):

                    st.error(
                        f"FastAPI Error: "
                        f"{response.status_code}"
                    )


                    st.code(
                        response.text
                    )


                else:

                    api_result = (
                        response.json()
                    )


                    prediction = int(
                        api_result[
                            "prediction"
                        ]
                    )


                    probability = float(
                        api_result[
                            "default_probability"
                        ]
                    )


                    risk_level = (
                        api_result.get(
                            "risk_level"
                        )
                    )


                    if not risk_level:

                        if probability < 0.40:

                            risk_level = (
                                "LOW"
                            )

                        elif probability < 0.70:

                            risk_level = (
                                "MEDIUM"
                            )

                        else:

                            risk_level = (
                                "HIGH"
                            )


                    prediction_text = (

                        "HIGH RISK"

                        if prediction == 1

                        else "LOW RISK"
                    )


                    assessment_id = (
                        api_result.get(
                            "assessment_id"
                        )
                    )


                    result = {

                        "assessment_id":
                            assessment_id,

                        "probability":
                            probability,

                        "prediction":
                            prediction,

                        "prediction_text":
                            prediction_text,

                        "risk_level":
                            risk_level,

                        "income":
                            income,

                        "credit":
                            credit,

                        "annuity":
                            annuity
                    }


                    st.session_state[
                        "last_prediction"
                    ] = result


                    if api_result.get(
                        "saved_to_database"
                    ):

                        st.success(
                            f"✓ Assessment saved to MySQL"
                            + (
                                f" · ID #{assessment_id}"
                                if assessment_id
                                else ""
                            )
                        )


                    st.rerun()


            except (
                requests.exceptions
                .ConnectionError
            ):

                st.error(
                    "FastAPI server is not running."
                )


            except (
                requests.exceptions
                .Timeout
            ):

                st.error(
                    "FastAPI request timed out."
                )


            except Exception as e:

                st.error(
                    f"Prediction Error: {e}"
                )


        # ====================================================
        # RESULT
        # ====================================================

        if (
            st.session_state[
                "last_prediction"
            ]
        ):

            result = (
                st.session_state[
                    "last_prediction"
                ]
            )


            probability = float(
                result[
                    "probability"
                ]
            )


            risk_level = (
                result[
                    "risk_level"
                ]
            )


            if risk_level == "LOW":

                risk_class = (
                    "risk-low"
                )


            elif risk_level == "MEDIUM":

                risk_class = (
                    "risk-medium"
                )


            else:

                risk_class = (
                    "risk-high"
                )


            st.divider()


            render_stepper(
                4
            )


            left, right = st.columns(

                [1.25, 1],

                gap="large"
            )


            with left:

                a, b = st.columns(
                    2
                )


                with a:

                    st.markdown(
                        f"""
<div class="kpi">

<div class="kpi-label">
Annual Income
</div>

<div class="kpi-value">
{result['income']:,.0f}
</div>

<div class="kpi-caption">
Applicant income
</div>

</div>
""",
                        unsafe_allow_html=True
                    )


                with b:

                    st.markdown(
                        f"""
<div class="kpi">

<div class="kpi-label">
Requested Credit
</div>

<div class="kpi-value">
{result['credit']:,.0f}
</div>

<div class="kpi-caption">
Loan amount
</div>

</div>
""",
                        unsafe_allow_html=True
                    )


                st.write("")


                a, b = st.columns(
                    2
                )


                with a:

                    st.markdown(
                        f"""
<div class="kpi">

<div class="kpi-label">
Annuity
</div>

<div class="kpi-value">
{result['annuity']:,.0f}
</div>

<div class="kpi-caption">
Repayment obligation
</div>

</div>
""",
                        unsafe_allow_html=True
                    )


                with b:

                    burden = (

                        result[
                            "annuity"
                        ]

                        /

                        max(
                            result[
                                "income"
                            ],
                            1
                        )

                        * 100
                    )


                    st.markdown(
                        f"""
<div class="kpi">

<div class="kpi-label">
Annuity / Income
</div>

<div class="kpi-value">
{burden:.1f}%
</div>

<div class="kpi-caption">
Financial burden ratio
</div>

</div>
""",
                        unsafe_allow_html=True
                    )


            with right:

                st.markdown(
                    f"""
<div class="risk-card">

<div class="cg-panel-title">
AI Risk Assessment
</div>

<br>

<div class="risk-number {risk_class}">
{probability * 100:.2f}%
</div>

<div class="cg-panel-sub">
Estimated default probability
</div>

<br>

<div
class="risk-number {risk_class}"
style="font-size:27px"
>
{risk_level} RISK
</div>

<br>

<span class="badge-purple">
ML · Logistic Regression
</span>

</div>
""",
                    unsafe_allow_html=True
                )


            st.write("")


            if risk_level == "LOW":

                st.success(
                    "🟢 Applicant currently shows "
                    "a lower estimated default risk."
                )


            elif risk_level == "MEDIUM":

                st.warning(
                    "🟡 Moderate default risk. "
                    "Additional review is recommended."
                )


            else:

                st.error(
                    "🔴 Elevated default risk. "
                    "Manual credit review is recommended."
                )


    # ========================================================
    # AI ASSISTANT
    # ========================================================

    elif page == "🤖 AI Assistant":

        render_header(

            "AI Credit Assistant",

            "Gemini-powered RAG credit policy intelligence"
        )


        if not GEMINI_API_KEY:

            st.error(
                "Gemini API key not found."
            )

            st.stop()


        if not (
            KNOWLEDGE_BASE_PATH.exists()
        ):

            st.error(
                "Knowledge base not found."
            )

            st.stop()


        st.success(
            "● RAG KNOWLEDGE BASE CONNECTED"
        )


        st.caption(
            "Gemini Embeddings + "
            "Vector Retrieval + Gemini"
        )


        st.write("")


        for message in (
            st.session_state[
                "chat_messages"
            ]
        ):

            with st.chat_message(
                message[
                    "role"
                ]
            ):

                st.markdown(
                    message[
                        "content"
                    ]
                )


        question = (
            st.chat_input(

                "Ask about credit risk, "
                "loan policies or manual review..."
            )
        )


        if question:

            st.session_state[
                "chat_messages"
            ].append(
                {
                    "role":
                        "user",

                    "content":
                        question
                }
            )


            with st.chat_message(
                "user"
            ):

                st.markdown(
                    question
                )


            with st.chat_message(
                "assistant"
            ):

                try:

                    with st.spinner(
                        "Searching CreditGuard "
                        "knowledge base..."
                    ):

                        answer = (
                            ask_rag(
                                question
                            )
                        )


                    st.markdown(
                        answer
                    )


                    st.session_state[
                        "chat_messages"
                    ].append(
                        {
                            "role":
                                "assistant",

                            "content":
                                answer
                        }
                    )


                except Exception as e:

                    st.error(
                        f"RAG Error: {e}"
                    )


        if st.button(
            "🗑 Clear Conversation"
        ):

            st.session_state[
                "chat_messages"
            ] = []


            st.rerun()


    # ========================================================
    # MYSQL HISTORY
    # ========================================================

    elif page == "🗄️ MySQL History":

        render_header(

            "MySQL Assessment History",

            "Permanent credit-risk assessments stored in MySQL"
        )


        st.success(
            "● DATABASE HISTORY"
        )


        st.write("")


        refresh_history = st.button(
            "↻ Refresh Database History"
        )


        if refresh_history:

            st.rerun()


        try:

            with st.spinner(
                "Loading assessments from MySQL..."
            ):

                response = (
                    requests.get(

                        FASTAPI_HISTORY_URL,

                        timeout=15
                    )
                )


            if response.status_code != 200:

                st.error(
                    "Could not load assessment history."
                )


                st.code(
                    response.text
                )


            else:

                history_data = (
                    response.json()
                )


                history = (
                    history_data.get(
                        "assessments",
                        []
                    )
                )


                if not history:

                    st.info(
                        "No assessments are stored "
                        "in MySQL yet."
                    )


                else:

                    low_count = sum(
                        1
                        for item in history
                        if (
                            item.get(
                                "risk_level"
                            )
                            == "LOW"
                        )
                    )


                    medium_count = sum(
                        1
                        for item in history
                        if (
                            item.get(
                                "risk_level"
                            )
                            == "MEDIUM"
                        )
                    )


                    high_count = sum(
                        1
                        for item in history
                        if (
                            item.get(
                                "risk_level"
                            )
                            == "HIGH"
                        )
                    )


                    m1, m2, m3, m4 = (
                        st.columns(4)
                    )


                    m1.metric(
                        "Total Assessments",
                        len(history)
                    )


                    m2.metric(
                        "Low Risk",
                        low_count
                    )


                    m3.metric(
                        "Medium Risk",
                        medium_count
                    )


                    m4.metric(
                        "High Risk",
                        high_count
                    )


                    st.write("")


                    for item in history:

                        name = html.escape(
                            str(
                                item.get(
                                    "customer_name"
                                )
                                or "Unknown Applicant"
                            )
                        )


                        dob = html.escape(
                            str(
                                item.get(
                                    "customer_dob"
                                )
                                or "Unknown"
                            )
                        )


                        customer_id = html.escape(
                            str(
                                item.get(
                                    "customer_id"
                                )
                                or "Unknown"
                            )
                        )


                        nationality = html.escape(
                            str(
                                item.get(
                                    "nationality"
                                )
                                or "Unknown"
                            )
                        )


                        risk = str(
                            item.get(
                                "risk_level"
                            )
                            or "UNKNOWN"
                        )


                        created_at = html.escape(
                            str(
                                item.get(
                                    "created_at"
                                )
                                or ""
                            )
                        )


                        probability = float(
                            item.get(
                                "default_probability"
                            )
                            or 0
                        )


                        assessment_id = (
                            item.get(
                                "id",
                                "-"
                            )
                        )


                        prediction = (
                            item.get(
                                "prediction"
                            )
                        )


                        if risk == "LOW":

                            risk_css = (
                                "history-low"
                            )

                        elif risk == "MEDIUM":

                            risk_css = (
                                "history-medium"
                            )

                        else:

                            risk_css = (
                                "history-high"
                            )


                        st.markdown(
                            f"""
<div class="cg-panel">

<div class="field-row">

<span class="field-name">
Assessment ID
</span>

<span class="field-value">
#{assessment_id}
</span>

</div>


<div class="field-row">

<span class="field-name">
Applicant
</span>

<span class="field-value">
{name}
</span>

</div>


<div class="field-row">

<span class="field-name">
Date of Birth
</span>

<span class="field-value">
{dob}
</span>

</div>


<div class="field-row">

<span class="field-name">
Customer ID
</span>

<span class="field-value">
{customer_id}
</span>

</div>


<div class="field-row">

<span class="field-name">
Nationality
</span>

<span class="field-value">
{nationality}
</span>

</div>


<div class="field-row">

<span class="field-name">
Prediction
</span>

<span class="field-value">
{prediction}
</span>

</div>


<div class="field-row">

<span class="field-name">
Default Probability
</span>

<span class="field-value">
{probability * 100:.2f}%
</span>

</div>


<div class="field-row">

<span class="field-name">
Risk Level
</span>

<span class="field-value {risk_css}">
{risk}
</span>

</div>


<div class="field-row">

<span class="field-name">
Assessment Time
</span>

<span class="field-value">
{created_at}
</span>

</div>

</div>

<br>
""",
                            unsafe_allow_html=True
                        )


        except (
            requests.exceptions
            .ConnectionError
        ):

            st.error(
                "FastAPI server is not running."
            )


        except (
            requests.exceptions
            .Timeout
        ):

            st.error(
                "History request timed out."
            )


        except Exception as e:

            st.error(
                f"History Error: {e}"
            )


    # ========================================================
    # MODEL INTELLIGENCE
    # ========================================================

    elif page == "🧠 Model Intelligence":

        render_header(

            "Model Intelligence",

            "Machine Learning Architecture & Performance"
        )


        c1, c2, c3 = (
            st.columns(3)
        )


        c1.metric(
            "Recall",
            "66.18%"
        )


        c2.metric(
            "F1 Score",
            "25.91%"
        )


        c3.metric(
            "ROC-AUC",
            "74.32%"
        )


        st.write("")


        health = (
            get_system_health()
        )


        database_text = (
            "Connected"

            if (
                health
                and health.get(
                    "database",
                    {}
                ).get(
                    "connected"
                )
            )

            else "Unavailable"
        )


        st.markdown(
            f"""
<div class="cg-panel">

<div class="cg-panel-title">
🤖 System Intelligence Stack
</div>

<div class="field-row">
<span class="field-name">Project</span>
<span class="field-value">{PROJECT_NAME}</span>
</div>

<div class="field-row">
<span class="field-name">Developer</span>
<span class="field-value">{DEVELOPER_NAME}</span>
</div>

<div class="field-row">
<span class="field-name">Project Date</span>
<span class="field-value">{PROJECT_DATE}</span>
</div>

<div class="field-row">
<span class="field-name">ML Model</span>
<span class="field-value">Logistic Regression</span>
</div>

<div class="field-row">
<span class="field-name">Problem Type</span>
<span class="field-value">Binary Classification</span>
</div>

<div class="field-row">
<span class="field-name">Backend</span>
<span class="field-value">FastAPI</span>
</div>

<div class="field-row">
<span class="field-name">Frontend</span>
<span class="field-value">Streamlit</span>
</div>

<div class="field-row">
<span class="field-name">Database</span>
<span class="field-value">
MySQL · {database_text}
</span>
</div>

<div class="field-row">
<span class="field-name">Identity AI</span>
<span class="field-value">
OpenCV + Tesseract + Gemini Vision
</span>
</div>

<div class="field-row">
<span class="field-name">RAG</span>
<span class="field-value">
Gemini Embeddings + Vector Retrieval
</span>
</div>

</div>
""",
            unsafe_allow_html=True
        )


        st.write("")


        st.subheader(
            "🏗 System Architecture"
        )


        st.code(
            """
                         CREDITGUARD AI
                               │
                               ▼
                         ID CARD IMAGE
                               │
                               ▼
                     OPENCV PREPROCESSING
                               │
                               ▼
                     MULTI-PASS TESSERACT
                               │
                               ▼
                         RAW OCR TEXT
                               │
                               ▼
                     GEMINI VISION PARSER
                               │
                               ▼
                  NAME / DOB / ID / NATIONALITY
                               │
                               ▼
                       VERIFIED APPLICANT
                               │
                               ▼
                         STREAMLIT UI
                               │
                     ┌─────────┴─────────┐
                     ▼                   ▼
               RISK ANALYSIS       AI ASSISTANT
                     │                   │
                     ▼                   ▼
                  FASTAPI           POLICY DOCX
                     │                   │
                     ▼                   ▼
               PREPROCESSING            CHUNKS
                     │                   │
                     ▼                   ▼
           LOGISTIC REGRESSION    GEMINI EMBEDDINGS
                     │                   │
                     ▼                   ▼
            DEFAULT PROBABILITY    VECTOR RETRIEVAL
                     │
                     ▼
                   MYSQL
                     │
                     ▼
             PERMANENT HISTORY
"""
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    f"""
<div class="cg-footer">

<span>
🛡️ {PROJECT_NAME} · {PROJECT_DATE}
</span>

<span>
Designed & Developed by
<strong>
{DEVELOPER_NAME}
</strong>
</span>

</div>
""",
    unsafe_allow_html=True
)