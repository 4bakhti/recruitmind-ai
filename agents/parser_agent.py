"""CV Parser Agent (Gemini).

Extracts raw text from a PDF or DOCX file, then asks Gemini to structure it
into the minimal `Candidate` model.
"""

import json
import logging
import os
from pathlib import Path

from docx import Document
from dotenv import load_dotenv
from google import genai
from pydantic import ValidationError
from pypdf import PdfReader

from models.candidate import Candidate

load_dotenv()

logger = logging.getLogger(__name__)

MODEL = "gemini-2.5-flash"

_client: genai.Client | None = None


def _get_client() -> genai.Client:
    # Lazy so importing this module (e.g. in tests) never requires an API key
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    return _client


def extract_text(file_path: str) -> str:
    """Extract raw text from a PDF or DOCX file. Returns "" on failure."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        if suffix == ".docx":
            doc = Document(str(path))
            return "\n".join(p.text for p in doc.paragraphs)
        logger.error("Unsupported file type: %s", suffix)
        return ""
    except Exception:
        logger.exception("Failed to extract text from %s", file_path)
        return ""


def _build_prompt(raw_text: str) -> str:
    schema = json.dumps(Candidate.model_json_schema())
    return (
        "You are a CV parsing assistant. Extract structured data from the CV "
        "text below.\n\n"
        "Return ONLY a valid JSON object matching this JSON schema — no "
        "markdown fences, no preamble, no explanation:\n"
        f"{schema}\n\n"
        "Rules:\n"
        "- If a field is not present in the CV, use null (or [] for lists).\n"
        "- Do not invent information that is not in the CV.\n"
        "- Leave raw_text as null; it is filled in separately.\n\n"
        f"CV TEXT:\n{raw_text}"
    )


def parse_cv_text(raw_text: str) -> Candidate | None:
    """Send raw CV text to Gemini and parse the response into a Candidate.

    Returns None on any failure (empty input, API error, bad JSON) — never
    raises.
    """
    if not raw_text.strip():
        logger.warning("No text provided to parse")
        return None

    try:
        response = _get_client().models.generate_content(
            model=MODEL,
            contents=_build_prompt(raw_text),
            config=genai.types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        text = (response.text or "").strip()

        # Defensive: tolerate markdown fences despite the prompt forbidding them
        if text.startswith("```"):
            start = text.find("{")
            end = text.rfind("}")
            if start == -1 or end == -1:
                raise ValueError("No JSON object found in model response")
            text = text[start : end + 1]

        candidate = Candidate.model_validate_json(text)
        candidate.raw_text = raw_text
        return candidate

    except (json.JSONDecodeError, ValidationError, ValueError) as e:
        logger.error("Failed to parse Gemini response into Candidate: %s", e)
        return None
    except Exception as e:
        logger.error("Gemini error while parsing CV: %s", e)
        return None


def parse_cv(file_path: str) -> Candidate | None:
    """Full pipeline: file path -> raw text -> structured Candidate."""
    raw_text = extract_text(file_path)
    if not raw_text.strip():
        logger.error("No text could be extracted from %s", file_path)
        return None
    return parse_cv_text(raw_text)
