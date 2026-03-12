from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI

from config import MODEL, OPENAI_API_KEY


class InvestmentHypothesisGenerator:
    """
    Génère et met à jour des hypothèses d'investissement
    à partir de l'analyse thématique et temporelle.
    """

    def __init__(self) -> None:
        if not OPENAI_API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY non défini dans l'environnement ou le fichier .env."
            )
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.system_prompt = self._load_system_prompt()

    def _load_system_prompt(self) -> str:
        prompts_dir = Path(__file__).resolve().parents[1] / "prompts"
        prompt_path = prompts_dir / "investment_logic.txt"
        with prompt_path.open("r", encoding="utf-8") as f:
            return f.read().strip()

    # ------------------------------------------------------------------
    # Hypothèse generation
    # ------------------------------------------------------------------
    def generate_hypotheses(
        self,
        thematic_analysis: Dict[str, Any],
        temporal_comparison: Dict[str, Any],
        existing_hypotheses: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Appelle GPT-4o pour générer de nouvelles hypothèses d'investissement.

        Parameters
        ----------
        thematic_analysis:
            Dict des thèmes -> {summary, key_facts, actors, signals}
        temporal_comparison:
            Résultat de TemporalComparator.compare_with_history.
        existing_hypotheses:
            Liste d'hypothèses déjà stockées, pour éviter les doublons.

        Returns
        -------
        List[Dict[str, Any]]:
            Liste de nouvelles hypothèses au format spécifié.
        """
        # Contexte compact pour rester dans des limites raisonnables
        context = {
            "thematic_analysis": thematic_analysis,
            "temporal_comparison": temporal_comparison,
            "existing_hypotheses": [
                {
                    "theme": h.get("theme"),
                    "hypothesis": h.get("hypothesis"),
                    "status": h.get("status"),
                    "confidence_score": h.get("confidence_score"),
                }
                for h in existing_hypotheses
            ],
        }

        user_content = json.dumps(context, ensure_ascii=False, indent=2)

        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": (
                        "Here is the structured context for this review. "
                        "Use it to generate 2–4 investment hypotheses.\n\n"
                        f"{user_content}"
                    ),
                },
            ],
            temperature=0.4,
        )

        raw = response.choices[0].message.content or "[]"
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # fallback: essayer d'extraire un tableau JSON
            import re

            match = re.search(r"\[[\s\S]*\]", raw)
            if not match:
                raise
            data = json.loads(match.group(0))

        # Garantir que c'est une liste de dicts
        if not isinstance(data, list):
            return []

        cleaned: List[Dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            cleaned.append(item)
        return cleaned

    # ------------------------------------------------------------------
    # Hypothèse update
    # ------------------------------------------------------------------
    def update_existing_hypothesis(
        self,
        hypothesis: Dict[str, Any],
        new_analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Ré-évalue une hypothèse existante à la lumière d'une nouvelle analyse.

        Utilise GPT-4o pour ajuster:
          - confidence_score
          - supporting_signals / counter_signals
          - confidence_rationale

        Returns
        -------
        Dict[str, Any]:
            Hypothèse mise à jour.
        """
        theme = hypothesis.get("theme")
        context = {
            "hypothesis": hypothesis,
            "new_analysis": new_analysis,
        }

        user_text = (
            "You are updating an existing investment hypothesis given new "
            "thematic analysis for the same or related themes.\n\n"
            "Return ONLY the updated hypothesis object in JSON, with the same "
            "fields as the input, but with adjusted confidence_score, "
            "supporting_signals, counter_signals, and confidence_rationale.\n\n"
            f"Context for theme '{theme}':\n"
            f"{json.dumps(context, ensure_ascii=False, indent=2)}"
        )

        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an investment strategist updating the "
                        "strength of an existing hypothesis in light of new data. "
                        "Return ONLY valid JSON for the updated hypothesis."
                    ),
                },
                {"role": "user", "content": user_text},
            ],
            temperature=0.3,
        )

        raw = response.choices[0].message.content or "{}"
        try:
            updated = json.loads(raw)
        except json.JSONDecodeError:
            # fallback minimal: conserver l'hypothèse telle quelle
            return hypothesis

        if not isinstance(updated, dict):
            return hypothesis

        # Merge soft: privilégier les champs du modèle, en gardant les autres
        merged = {**hypothesis, **updated}
        return merged

