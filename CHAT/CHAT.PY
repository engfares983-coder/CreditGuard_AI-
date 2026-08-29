from pathlib import Path
import os

from dotenv import load_dotenv
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DOCX_PATH = (
    BASE_DIR
    / "credit_risk_loan_policy_knowledge_base.docx"
)

ENV_PATH = BASE_DIR / ".env"


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv(ENV_PATH)

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError(
        "OPENAI_API_KEY was not found in CHAT/.env"
    )


# ============================================================
# OPENAI CLIENT
# ============================================================

client = OpenAI(
    api_key=api_key
)


# ============================================================
# READ WORD DOCUMENT
# ============================================================

def load_docx_text(docx_path):

    if not docx_path.exists():

        raise FileNotFoundError(
            f"Word file not found: {docx_path}"
        )

    document = Document(
        str(docx_path)
    )

    sections = []

    current_text = []

    section_number = 1

    for paragraph in document.paragraphs:

        text = paragraph.text.strip()

        if not text:
            continue

        current_text.append(text)

        # Split roughly every group of paragraphs
        if len(current_text) >= 8:

            sections.append(
                {
                    "page": section_number,
                    "text": "\n".join(
                        current_text
                    )
                }
            )

            current_text = []

            section_number += 1

    # Add remaining text
    if current_text:

        sections.append(
            {
                "page": section_number,
                "text": "\n".join(
                    current_text
                )
            }
        )

    return sections


# ============================================================
# SPLIT TEXT INTO CHUNKS
# ============================================================

def create_chunks(
    pages,
    chunk_size=900,
    overlap=150
):

    chunks = []

    for page_data in pages:

        text = page_data["text"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk = text[
                start:end
            ]

            if chunk.strip():

                chunks.append(
                    {
                        "page": page_data["page"],
                        "text": chunk.strip()
                    }
                )

            start += (
                chunk_size
                - overlap
            )

    return chunks


# ============================================================
# RETRIEVER
# ============================================================

class SimpleRetriever:

    def __init__(
        self,
        chunks
    ):

        self.chunks = chunks

        self.documents = [
            chunk["text"]
            for chunk in chunks
        ]

        self.vectorizer = (
            TfidfVectorizer(
                stop_words="english"
            )
        )

        self.document_matrix = (
            self.vectorizer.fit_transform(
                self.documents
            )
        )


    def search(
        self,
        question,
        top_k=4
    ):

        question_vector = (
            self.vectorizer.transform(
                [question]
            )
        )

        similarities = cosine_similarity(
            question_vector,
            self.document_matrix
        )[0]

        best_indices = (
            similarities
            .argsort()[::-1]
            [:top_k]
        )

        results = []

        for index in best_indices:

            if similarities[index] <= 0:
                continue

            results.append(
                {
                    "page":
                        self.chunks[index][
                            "page"
                        ],

                    "text":
                        self.chunks[index][
                            "text"
                        ],

                    "score":
                        float(
                            similarities[index]
                        )
                }
            )

        return results


# ============================================================
# BUILD CONTEXT
# ============================================================

def build_context(
    results
):

    context_parts = []

    for result in results:

        context_parts.append(
            f"""
Section {result['page']}

{result['text']}
"""
        )

    return "\n\n".join(
        context_parts
    )


# ============================================================
# ASK RAG
# ============================================================

def ask_rag(
    question,
    retriever
):

    results = retriever.search(
        question,
        top_k=4
    )

    if not results:

        return (
            "I could not find enough information "
            "in the credit policy knowledge base."
        )

    context = build_context(
        results
    )

    prompt = f"""
You are a Credit Policy Assistant.

Answer the user's question ONLY using the
knowledge-base context provided below.

If the answer is not contained in the context,
say:

"I could not find that information in the
credit policy knowledge base."

Do not invent banking rules or policies.

Explain the answer clearly and briefly.

KNOWLEDGE BASE:

{context}

USER QUESTION:

{question}
"""

    response = client.responses.create(
        model="gpt-5.6-luna",
        input=prompt
    )

    return response.output_text


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "Loading Credit Risk Knowledge Base..."
    )

    pages = load_docx_text(
        DOCX_PATH
    )

    print(
        f"Loaded {len(pages)} document sections."
    )

    chunks = create_chunks(
        pages
    )

    print(
        f"Created {len(chunks)} text chunks."
    )

    retriever = SimpleRetriever(
        chunks
    )

    print(
        "\nCredit Policy RAG is ready."
    )

    print(
        "Type 'exit' to stop.\n"
    )

    while True:

        question = input(
            "You: "
        ).strip()

        if question.lower() in [
            "exit",
            "quit"
        ]:

            print(
                "Goodbye."
            )

            break

        if not question:

            continue

        try:

            answer = ask_rag(
                question,
                retriever
            )

            print(
                "\nAssistant:"
            )

            print(
                answer
            )

            print(
                "\n"
                + "=" * 60
                + "\n"
            )

        except Exception as e:

            print(
                f"\nError: {e}\n"
            )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()