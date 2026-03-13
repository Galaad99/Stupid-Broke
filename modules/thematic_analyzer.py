from __future__ import annotations

import base64
import json
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import fitz  # PyMuPDF
from openai import OpenAI

from config import MODEL, OPENAI_API_KEY, THEMES


class ThematicAnalyzer:
    def __init__(self, base_data_dir: str | os.PathLike | None = None) -> None:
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
        self.system_prompt = self._load_system_prompt()

    def _load_system_prompt(self) -> str:
        prompts_dir = Path(__file__).resolve().parents[1] / "prompts"
        prompt_path = prompts_dir / "thematic_analysis.txt"
        with prompt_path.open("r", encoding="utf-8") as f:
            return f.read().strip()

    # ------------------------------------------------------------------
    # Core analysis
    # ------------------------------------------------------------------
    def _analyze_chunk(self, text: str, filename: str) -> Dict[str, Any]:
        """
        Send a single chunk to the OpenAI API and parse JSON response.
        """
        if not text.strip():
            return {}

        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Filename: {filename}\n"
                        f"Text chunk to analyze:\n\n{text}"
                    ),
                },
            ],
            temperature=0.2,
        )

        raw = response.choices[0].message.content or ""
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # En dernier recours, essayer de récupérer la première structure JSON
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if not match:
                raise
            return json.loads(match.group(0))

    def analyze_themes(self, text_chunks: List[str], filename: str) -> Dict[str, Any]:
        """
        Analyze all chunks and aggregate theme-level results.

        Returns a dict keyed by theme name, where each value contains:
        - summary: str
        - key_facts: list[str]
        - actors: list[str]
        - signals: list[str]
        """
        chunk_results: List[Dict[str, Any]] = []
        for chunk in text_chunks:
            result = self._analyze_chunk(chunk, filename)
            if result:
                chunk_results.append(result)

        return self.merge_chunk_results(chunk_results)

    def merge_chunk_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Merge theme analyses across multiple chunks.

        - Concatenate summaries.
        - Deduplicate key_facts, actors, signals while preserving order.
        """
        merged: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {
                "summary": "",
                "key_facts": [],
                "actors": [],
                "signals": [],
            }
        )

        for chunk_result in results:
            for theme, content in chunk_result.items():
                if theme not in THEMES:
                    # ignorer tout thème non reconnu
                    continue

                existing = merged[theme]

                summary = (content.get("summary") or "").strip()
                if summary:
                    if existing["summary"]:
                        existing["summary"] += "\n\n" + summary
                    else:
                        existing["summary"] = summary

                for field in ("key_facts", "actors", "signals"):
                    items = content.get(field) or []
                    if not isinstance(items, list):
                        continue
                    for item in items:
                        if not isinstance(item, str):
                            continue
                        item_clean = item.strip()
                        if item_clean and item_clean not in existing[field]:
                            existing[field].append(item_clean)

        return dict(merged)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _processed_analysis_path_for(self, filename: str) -> Path:
        # filename is expected to be a simple name like "report_2025-01-01.pdf"
        stem = Path(filename).stem
        return self.processed_dir / f"{stem}_analysis.json"

    def _infer_date_from_text(self, text: str) -> str | None:
        """
        Essaie d'extraire une date de parution à partir du texte du PDF.

        On privilégie les formats français usuels du type
        '12 mars 2026', puis quelques formats numériques.
        """
        if not text:
            return None

        # On limite la recherche aux premiers caractères pour rester léger
        snippet = text[:8000]

        # Mois en français (minuscules pour simplifier les comparaisons)
        month_map = {
            "janvier": 1,
            "fevrier": 2,
            "février": 2,
            "mars": 3,
            "avril": 4,
            "mai": 5,
            "juin": 6,
            "juillet": 7,
            "aout": 8,
            "août": 8,
            "septembre": 9,
            "octobre": 10,
            "novembre": 11,
            "decembre": 12,
            "décembre": 12,
        }

        # 1) Forme « 12 mars 2026 »
        pattern_fr = re.compile(
            r"\b(\d{1,2})\s+("
            r"janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|"
            r"septembre|octobre|novembre|décembre|decembre"
            r")\s+(\d{4})",
            flags=re.IGNORECASE,
        )
        m = pattern_fr.search(snippet)
        if m:
            day_str, month_str, year_str = m.groups()
            month_key = month_str.lower()
            # Normaliser les accents simples
            month_key = (
                month_key.replace("é", "e")
                .replace("è", "e")
                .replace("ê", "e")
                .replace("û", "u")
                .replace("ù", "u")
                .replace("ï", "i")
                .replace("î", "i")
                .replace("ô", "o")
                .replace("ö", "o")
                .replace("à", "a")
            )
            month = month_map.get(month_key, month_map.get(month_str.lower()))
            try:
                if month:
                    day = int(day_str)
                    year = int(year_str)
                    return datetime(year, month, day).date().isoformat()
            except ValueError:
                pass

        # 2) Forme « septembre 2025 » (mois + année, sans jour explicite)
        pattern_month_year_fr = re.compile(
            r"\b("
            r"janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|"
            r"septembre|octobre|novembre|décembre|decembre"
            r")\s+(\d{4})",
            flags=re.IGNORECASE,
        )
        m_my = pattern_month_year_fr.search(snippet)
        if m_my:
            month_str, year_str = m_my.groups()
            month_key = month_str.lower()
            month_key = (
                month_key.replace("é", "e")
                .replace("è", "e")
                .replace("ê", "e")
                .replace("û", "u")
                .replace("ù", "u")
                .replace("ï", "i")
                .replace("î", "i")
                .replace("ô", "o")
                .replace("ö", "o")
                .replace("à", "a")
            )
            month = month_map.get(month_key, month_map.get(month_str.lower()))
            try:
                if month:
                    year = int(year_str)
                    # Par convention, on prend le 1er du mois si seul mois+année sont indiqués.
                    return datetime(year, month, 1).date().isoformat()
            except ValueError:
                pass

        # 3) Forme numérique JJ/MM/AAAA
        pattern_num_fr = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})")
        m2 = pattern_num_fr.search(snippet)
        if m2:
            d, mth, y = m2.groups()
            try:
                return datetime(int(y), int(mth), int(d)).date().isoformat()
            except ValueError:
                pass

        # 4) Formes ISO (au cas où) dans le texte
        pattern_iso = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
        m3 = pattern_iso.search(snippet)
        if m3:
            y, mth, d = m3.groups()
            try:
                return datetime(int(y), int(mth), int(d)).date().isoformat()
            except ValueError:
                pass

        return None

    def _infer_review_date(self, filename: str) -> str:
        """
        Déduit la review_date à partir :
        1. Du nom de fichier (s'il contient une date explicite)
        2. Du texte extrait du PDF (recherche d'une date de parution)
        3. À défaut, de la couverture du PDF via vision
        4. En dernier recours, de la date du jour.

        Supports patterns like:
        - YYYY-MM-DD
        - YYYYMMDD
        """
        name = Path(filename).name

        # Try YYYY-MM-DD
        match_iso = re.search(r"(\d{4})-(\d{2})-(\d{2})", name)
        if match_iso:
            try:
                year, month, day = map(int, match_iso.groups())
                return datetime(year, month, day).date().isoformat()
            except ValueError:
                pass

        # Try YYYYMMDD
        match_compact = re.search(r"(\d{4})(\d{2})(\d{2})", name)
        if match_compact:
            try:
                year, month, day = map(int, match_compact.groups())
                return datetime(year, month, day).date().isoformat()
            except ValueError:  # pragma: no cover - fallback
                pass

        # 3) Interroger d'abord la couverture du PDF via la vision pour extraire
        #    une date de parution explicite (en évitant les dates d'événements).
        cover_date = self._infer_date_from_pdf_cover(filename)
        if cover_date:
            return cover_date

        # 4) Si la vision ne renvoie rien d'exploitable, retenter à partir
        #    du texte brut déjà extrait pour ce PDF.
        try:
            processed_dir = self.base_data_dir / "processed"
            raw_path = processed_dir / f"{Path(filename).stem}.json"
            if raw_path.is_file():
                with raw_path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                text = str(data.get("text") or "")
                inferred = self._infer_date_from_text(text)
                if inferred:
                    return inferred
        except Exception:
            # En cas d'erreur de lecture / parsing, on retombe sur le fallback.
            pass

        # 5) Fallback: today's date
        return datetime.utcnow().date().isoformat()

    def _infer_date_from_pdf_cover(self, filename: str) -> str | None:
        """
        Utilise la vision pour lire la date de parution directement
        sur la couverture (ou la 2e page) du PDF, lorsque le texte
        déjà extrait ne contient pas de date exploitable.
        """
        # On essaie d'abord dans data/pdfs/, puis dans data/pdfs/processed/
        pdf_path = self.base_data_dir / "pdfs" / filename
        if not pdf_path.is_file():
            alt_path = self.base_data_dir / "pdfs" / "processed" / filename
            if alt_path.is_file():
                pdf_path = alt_path
            else:
                return None

        try:
            doc = fitz.open(pdf_path)  # type: ignore[arg-type]
        except Exception:
            return None

        try:
            max_pages = min(2, doc.page_count)
            for page_index in range(max_pages):
                page = doc.load_page(page_index)
                zoom = 150 / 72.0
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat)
                png_bytes = pix.tobytes("png")
                b64 = base64.b64encode(png_bytes).decode("ascii")

                prompt = (
                    "You see the cover or one of the first pages of a recurring PDF magazine "
                    "called 'Octogone'. On this page there may be many dates mentioned "
                    "(event dates, article dates, historical references, etc.).\n\n"
                    "Your task is to find the SINGLE publication date of the issue itself "
                    "(the magazine issue date), usually printed near the title or in the header, "
                    "for example 'Septembre 2025'.\n\n"
                    "VERY IMPORTANT:\n"
                    "- Ignore all dates that clearly refer to events described in articles "
                    "  (for example dates inside paragraphs or news stories).\n"
                    "- Do NOT guess or infer a date from context: only use a date that is "
                    "  explicitly printed as the issue/publication date.\n\n"
                    "If you find an explicit issue date, return ONLY one value:\n"
                    "- either in ISO format YYYY-MM-DD if the day is written,\n"
                    "- or YYYY-MM-01 if only month+year are written (e.g. 'Septembre 2025').\n\n"
                    "If you cannot clearly identify such a publication date, answer exactly: NONE."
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

                content = (response.choices[0].message.content or "").strip()
                if not content:
                    continue
                if content.upper().strip() == "NONE":
                    continue

                # Chercher d'abord une date ISO explicite
                m_iso = re.search(r"\d{4}-\d{2}-\d{2}", content)
                if m_iso:
                    return m_iso.group(0)

                # Sinon, réutiliser le parser texte générique sur la réponse brute
                inferred = self._infer_date_from_text(content)
                if inferred:
                    return inferred
        except Exception:
            return None
        finally:
            try:
                doc.close()
            except Exception:
                pass

        return None

    def save_analysis(self, analysis: Dict[str, Any], filename: str) -> str:
        """
        Save thematic analysis as JSON under data/processed/.

        Adds a top-level "review_date" inferred from the filename or
        defaulting to today's date.
        """
        path = self._processed_analysis_path_for(filename)
        payload = {
            "filename": filename,
            "review_date": self._infer_review_date(filename),
            "themes": analysis,
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return str(path)

