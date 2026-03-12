from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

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

    def _infer_review_date(self, filename: str) -> str:
        """
        Infer review_date from filename if possible, otherwise use today's date.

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
            except ValueError:
                pass

        # Fallback: today's date
        return datetime.utcnow().date().isoformat()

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

