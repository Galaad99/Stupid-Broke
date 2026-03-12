from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI

from config import MODEL, OPENAI_API_KEY


class TemporalComparator:
    """
    Compare une nouvelle analyse avec l’historique des revues.
    """

    def __init__(self) -> None:
        if not OPENAI_API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY non défini dans l'environnement ou le fichier .env."
            )
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        prompts_dir = Path(__file__).resolve().parents[1] / "prompts"
        self.prompt_path = prompts_dir / "temporal_comparison.txt"

    def _load_prompt(self) -> str:
        return self.prompt_path.read_text(encoding="utf-8").strip()

    # ------------------------------------------------------------------
    # Core comparison
    # ------------------------------------------------------------------
    def compare_with_history(
        self,
        new_analysis: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Compare une nouvelle analyse avec l'historique.

        new_analysis: dict semblable à *_analysis.json (filename, review_date, themes).
        history: liste de reviews précédentes, même structure.
        """
        if not history:
            return {
                "first_review": True,
                "intensifying_themes": [],
                "stable_themes": [],
                "declining_themes": [],
                "new_actors": [],
                "recurring_signals": [],
                "narrative_shifts": [],
            }

        system_prompt = self._load_prompt()

        # Ordonner l'historique par review_number croissant
        def _extract_num(review: Dict[str, Any]) -> int:
            try:
                return int(review.get("review_number") or 0)
            except (TypeError, ValueError):
                return 0

        history_sorted = sorted(history, key=_extract_num)

        # Garder uniquement les 3 dernières revues pour rester concis
        history_last_3 = history_sorted[-3:]
        payload = {
            "new_review": new_analysis,
            "history_last_3": history_last_3,
        }

        user_content = json.dumps(payload, ensure_ascii=False, indent=2)

        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        "Here is the structured data for the new review "
                        "and the last 3 historical reviews. "
                        "Perform the requested temporal comparison and "
                        "return ONLY the JSON object.\n\n"
                        f"{user_content}"
                    ),
                },
            ],
            temperature=0.3,
        )

        raw = response.choices[0].message.content or ""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # fallback basique : renvoyer une structure neutre
            return {
                "first_review": False,
                "intensifying_themes": [],
                "stable_themes": [],
                "declining_themes": [],
                "new_actors": [],
                "recurring_signals": [],
                "narrative_shifts": [],
            }

        # S'assurer que tous les champs existent
        result = {
            "first_review": bool(data.get("first_review", False)),
            "intensifying_themes": data.get("intensifying_themes") or [],
            "stable_themes": data.get("stable_themes") or [],
            "declining_themes": data.get("declining_themes") or [],
            "new_actors": data.get("new_actors") or [],
            "recurring_signals": data.get("recurring_signals") or [],
            "narrative_shifts": data.get("narrative_shifts") or [],
        }
        return result

    # ------------------------------------------------------------------
    # Theme timeline
    # ------------------------------------------------------------------
    def build_theme_timeline(
        self,
        theme: str,
        history: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Construit une timeline pour un thème donné à travers toutes les revues.

        Retourne une liste de dicts:
        - review_date
        - summary_excerpt
        - key_facts_count
        """
        timeline: List[Dict[str, Any]] = []
        for review in history:
            themes = review.get("themes", {})
            if not isinstance(themes, dict):
                continue
            if theme not in themes:
                continue

            theme_data = themes.get(theme, {}) or {}
            summary = str(theme_data.get("summary", "") or "")
            summary_excerpt = summary[:240].replace("\n", " ")
            key_facts = theme_data.get("key_facts") or []

            timeline.append(
                {
                    "review_date": review.get("review_date"),
                    "summary_excerpt": summary_excerpt,
                    "key_facts_count": len(key_facts),
                }
            )

        return timeline

