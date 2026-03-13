from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import fitz  # PyMuPDF
from openai import OpenAI

from config import MODEL, OPENAI_API_KEY


PAGE_SEPARATOR_TEMPLATE = "--- Page {page_number} ---\n"
CHUNK_OVERLAP_CHARS = 500


@dataclass
class ExtractedDocument:
    filename: str
    extraction_date: str
    char_count: int
    page_count: int
    text: str


class PDFExtractor:
    def __init__(
        self,
        base_data_dir: str | os.PathLike | None = None,
    ) -> None:
        """
        Parameters
        ----------
        base_data_dir:
            Base data directory. Processed files will be written under
            `<base_data_dir>/processed`. Defaults to the project `data/`
            folder, inferred from this file location.
        """
        if base_data_dir is None:
            self.base_data_dir = Path(__file__).resolve().parents[1] / "data"
        else:
            self.base_data_dir = Path(base_data_dir)
        self.processed_dir = self.base_data_dir / "processed"
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        if not OPENAI_API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY non défini dans l'environnement ou le fichier .env."
            )

        self.client = OpenAI(api_key=OPENAI_API_KEY)

    # ------------------------------------------------------------------
    # Extraction via GPT-4o Vision
    # ------------------------------------------------------------------
    def extract_text(
        self,
        pdf_path: str,
        skip_pages: List[int] | None = None,
    ) -> str:
        """
        Extract full raw text from a PDF by rendering each page as an image
        and sending it to GPT-4o Vision.

        Pages are concatenated with separators like `--- Page 3 ---`.

        Parameters
        ----------
        pdf_path:
            Path to the source PDF.
        skip_pages:
            List of page indices to skip. Supports negative indices
            (e.g. -1 for last page). Defaults to [-1] to skip only the
            back page, so the cover (where the publication date often
            appears) is preserved in the extracted text.
        """
        pdf_file = Path(pdf_path)
        if not pdf_file.is_file():
            raise FileNotFoundError(f"PDF introuvable: {pdf_file}")

        if skip_pages is None:
            skip_pages = [-1]

        doc = fitz.open(pdf_file)  # type: ignore[arg-type]
        n_pages = doc.page_count

        # Normalise les index de pages à ignorer
        skip_set: set[int] = set()
        for idx in skip_pages:
            if idx < 0:
                norm = n_pages + idx
            else:
                norm = idx
            if 0 <= norm < n_pages:
                skip_set.add(norm)

        parts: List[str] = []

        for page_index in range(n_pages):
            if page_index in skip_set:
                continue

            page = doc.load_page(page_index)
            parts.append(
                PAGE_SEPARATOR_TEMPLATE.format(page_number=page_index + 1)
            )

            # 150 DPI rendering
            zoom = 150 / 72.0
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat)
            png_bytes = pix.tobytes("png")
            b64 = base64.b64encode(png_bytes).decode("ascii")

            prompt = (
                "This is a page from a news review magazine. "
                "Extract ALL the text content visible on this page, "
                "preserving the logical reading order (title first, "
                "then body text column by column). "
                "Ignore page numbers, headers, footers, and decorative elements. "
                "Return only the extracted text, no commentary."
            )

            response = self.client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{b64}"
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                temperature=0,
            )

            page_text = response.choices[0].message.content or ""
            parts.append(page_text.strip())

        doc.close()
        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    # Chunking
    # ------------------------------------------------------------------
    def chunk_text(self, text: str, max_chars: int = 12000) -> List[str]:
        """
        Split text into overlapping chunks to respect LLM context limits.

        Uses a fixed overlap (default ~500 chars) to reduce the chance
        of cutting mid-sentence.
        """
        if not text:
            return []

        if max_chars <= CHUNK_OVERLAP_CHARS:
            raise ValueError(
                f"max_chars doit être > overlap ({CHUNK_OVERLAP_CHARS})."
            )

        chunks: List[str] = []
        start = 0
        length = len(text)
        overlap = CHUNK_OVERLAP_CHARS

        while start < length:
            end = min(start + max_chars, length)
            chunk = text[start:end]
            chunks.append(chunk)

            if end == length:
                break

            # reculer pour créer un chevauchement
            start = end - overlap

        return chunks

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _processed_path_for(self, pdf_path: str) -> Path:
        pdf_file = Path(pdf_path)
        stem = pdf_file.stem
        return self.processed_dir / f"{stem}.json"

    def save_extracted(self, text: str, pdf_path: str) -> str:
        """
        Save raw extracted text and metadata as JSON under `data/processed`.
        """
        pdf_file = Path(pdf_path)
        processed_path = self._processed_path_for(pdf_path)

        # simple way to estimate page_count: count separators
        page_count = text.count(PAGE_SEPARATOR_TEMPLATE.split("{")[0].strip()) or 1

        doc = ExtractedDocument(
            filename=pdf_file.name,
            extraction_date=datetime.utcnow().isoformat(timespec="seconds") + "Z",
            char_count=len(text),
            page_count=page_count,
            text=text,
        )

        with processed_path.open("w", encoding="utf-8") as f:
            json.dump(asdict(doc), f, ensure_ascii=False, indent=2)

        return str(processed_path)

    def load_extracted(self, pdf_path: str) -> Optional[Dict[str, Any]]:
        """
        Load an already processed JSON, if it exists.
        """
        processed_path = self._processed_path_for(pdf_path)
        if not processed_path.is_file():
            return None

        with processed_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            return None

        # Heuristique: si le texte est très court, on suppose que
        # l'extraction précédente a échoué (par ex. PDF scanné sans OCR)
        # et on force une nouvelle extraction (éventuellement OCR).
        char_count = data.get("char_count", 0)
        if char_count < 1000:
            return None

        return data


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m modules.pdf_extractor <chemin_vers_pdf>")
        sys.exit(1)

    pdf_path_arg = sys.argv[1]
    extractor = PDFExtractor()

    cached = extractor.load_extracted(pdf_path_arg)
    if cached is not None:
        text = cached.get("text", "")
        print("Texte chargé depuis le cache JSON existant.")
    else:
        text = extractor.extract_text(pdf_path_arg)
        extractor.save_extracted(text, pdf_path_arg)
        print("Texte extrait et sauvegardé.")

    chunks = extractor.chunk_text(text)
    total_chars = len(text)
    nb_chunks = len(chunks)

    print(f"Total characters: {total_chars}")
    print(f"Number of chunks: {nb_chunks}")
    print("First 300 characters:")
    print(text[:300])

