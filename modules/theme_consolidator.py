from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class ThematicBucket:
    """Représente un agrégat multi-revues pour un thème donné."""

    theme: str
    signals: List[Dict[str, Any]]
    key_facts: List[Dict[str, Any]]
    actors: List[Dict[str, Any]]


class ThemeConsolidator:
    """
    Construit des agrégats multi-revues par thème à partir de reviews_history.json.

    La structure retournée est pensée pour être passée telle quelle au générateur
    d'hypothèses, afin de produire des idées vraiment cross-PDF.
    """

    def __init__(self, kb_dir: Path) -> None:
        self.kb_dir = kb_dir
        self.reviews_path = self.kb_dir / "reviews_history.json"

    def _load_reviews(self) -> List[Dict[str, Any]]:
        if not self.reviews_path.is_file():
            return []
        import json

        try:
            data = json.loads(self.reviews_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        if not isinstance(data, list):
            return []
        return [r for r in data if isinstance(r, dict)]

    def build_buckets(self, max_reviews_per_theme: int | None = None) -> Dict[str, Dict[str, Any]]:
        """
        Construit des buckets par thème.

        Chaque bucket a la forme:
        {
          "theme": "...",
          "signals": [ { "text": str, "source": str, "review_date": str }, ... ],
          "key_facts": [ { "text": str, "source": str, "review_date": str }, ... ],
          "actors": [ { "name": str, "source": str, "review_date": str }, ... ],
        }
        """
        reviews = self._load_reviews()
        if not reviews:
            return {}

        # On veut les revues triées par date croissante pour pouvoir tronquer proprement
        def _review_sort_key(r: Dict[str, Any]) -> datetime:
            date_str = str(r.get("review_date") or "")
            try:
                return datetime.fromisoformat(date_str)
            except Exception:
                return datetime.min

        reviews_sorted = sorted(reviews, key=_review_sort_key)

        buckets: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {
                "theme": "",
                "signals": [],
                "key_facts": [],
                "actors": [],
            }
        )

        for rev in reviews_sorted:
            filename = str(rev.get("filename") or "")
            review_date = str(rev.get("review_date") or "")
            themes_map = rev.get("themes") or {}
            if not isinstance(themes_map, dict):
                continue

            for theme, content in themes_map.items():
                if not isinstance(content, dict):
                    continue
                bucket = buckets[theme]
                bucket["theme"] = theme

                # key_facts
                for fact in content.get("key_facts") or []:
                    if not isinstance(fact, str):
                        continue
                    bucket["key_facts"].append(
                        {
                            "text": fact.strip(),
                            "source": filename,
                            "review_date": review_date,
                        }
                    )

                # signals
                for sig in content.get("signals") or []:
                    if not isinstance(sig, str):
                        continue
                    bucket["signals"].append(
                        {
                            "text": sig.strip(),
                            "source": filename,
                            "review_date": review_date,
                        }
                    )

                # actors
                for act in content.get("actors") or []:
                    if not isinstance(act, str):
                        continue
                    bucket["actors"].append(
                        {
                            "name": act.strip(),
                            "source": filename,
                            "review_date": review_date,
                        }
                    )

        # Optionnel: limiter le nombre de revues contributrices par thème
        if max_reviews_per_theme is not None and max_reviews_per_theme > 0:
            # On tronque en gardant les items les plus récents (fin de liste),
            # et on garde un nombre raisonnable d'éléments par champ pour rester concis.
            max_signals_per_theme = max_reviews_per_theme * 8
            max_facts_per_theme = max_reviews_per_theme * 6
            max_actors_per_theme = max_reviews_per_theme * 4

            for theme, bucket in buckets.items():
                for field, limit in (
                    ("signals", max_signals_per_theme),
                    ("key_facts", max_facts_per_theme),
                    ("actors", max_actors_per_theme),
                ):
                    items = bucket.get(field) or []
                    if not isinstance(items, list):
                        continue
                    if len(items) > limit:
                        bucket[field] = items[-limit:]

        return {t: b for t, b in buckets.items()}

