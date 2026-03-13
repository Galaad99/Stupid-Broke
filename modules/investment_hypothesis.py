from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI

from config import MODEL, OPENAI_API_KEY
from modules.backtester import ConfidenceCalibrator

logger = logging.getLogger(__name__)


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
        self.calibrator = ConfidenceCalibrator()

    def _load_system_prompt(self) -> str:
        prompts_dir = Path(__file__).resolve().parents[1] / "prompts"
        prompt_path = prompts_dir / "investment_logic.txt"
        with prompt_path.open("r", encoding="utf-8") as f:
            return f.read().strip()

    def _load_calibration_stats(self) -> Dict[str, Dict[str, Any]] | None:
        """Charge calibration_stats.json si présent ; retourne by_theme ou None."""
        kb_dir = Path(__file__).resolve().parents[1] / "data" / "knowledge_base"
        path = kb_dir / "calibration_stats.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data.get("by_theme") if isinstance(data, dict) else None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Hypothèse generation
    # ------------------------------------------------------------------
    def _validate_hypotheses(self, hypotheses: List[Dict[str, Any]]) -> bool:
        """
        Validation encore plus souple : on garde un minimum de structure,
        mais on évite de rejeter des idées potentiellement intéressantes.
        - logic_chain: au moins 2 étapes
        - related_assets: au moins 1 actif spécifique
        - counter_signals: au moins 1 risque
        """
        for i, h in enumerate(hypotheses):
            chain = h.get("logic_chain") or []
            assets = h.get("related_assets") or []
            counter = h.get("counter_signals") or []
            if len(chain) < 2 or len(assets) < 1 or len(counter) < 1:
                logger.warning(
                    "Hypothesis %s (theme=%s) failed validation: logic_chain=%s, related_assets=%s, counter_signals=%s",
                    i,
                    h.get("theme"),
                    len(chain),
                    len(assets),
                    len(counter),
                )
                return False
        return True

    def _parse_hypotheses_response(self, raw: str) -> List[Dict[str, Any]]:
        """Parse raw GPT response into list of hypothesis dicts."""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            import re
            match = re.search(r"\[[\s\S]*\]", raw)
            if not match:
                raise
            data = json.loads(match.group(0))
        if not isinstance(data, list):
            return []
        return [h for h in data if isinstance(h, dict)]

    def _assign_confidence_label(self, score: float) -> str:
        if score < 0.25:
            return "Faible"
        if score < 0.40:
            return "Spéculatif"
        if score < 0.55:
            return "Modéré"
        if score < 0.70:
            return "Solide"
        if score < 0.85:
            return "Fort"
        return "Très fort"

    def _postprocess_confidence_distribution(
        self, hypotheses: List[Dict[str, Any]]
    ) -> None:
        """
        Applique une correction de distribution si les scores sont trop
        regroupés, puis assigne un label de confiance à chaque hypothèse.
        """
        if not hypotheses:
            return

        scores: List[float] = []
        for h in hypotheses:
            try:
                s = float(h.get("confidence_score") or 0.0)
            except Exception:
                s = 0.0
            scores.append(s)

        if scores and all(0.55 <= s <= 0.75 for s in scores):
            min_s = min(scores)
            max_s = max(scores)
            if max_s > min_s:
                try:
                    from rich.console import Console

                    console = Console()
                    console.print(
                        "[yellow]⚡ Confidence scores recalibrated — were too clustered[/yellow]"
                    )
                except Exception:
                    pass

                for h, s in zip(hypotheses, scores):
                    normalized = (s - min_s) / (max_s - min_s)
                    new_score = 0.35 + normalized * 0.35
                    h["confidence_score"] = new_score
                    rationale = str(h.get("confidence_rationale") or "").strip()
                    suffix = (
                        " (score recalibré pour refléter les différences relatives entre hypothèses)"
                    )
                    h["confidence_rationale"] = (rationale + suffix) if rationale else suffix

        # Assigner / mettre à jour le label de confiance
        for h in hypotheses:
            try:
                s = float(h.get("confidence_score") or 0.0)
            except Exception:
                s = 0.0
            h["confidence_label"] = self._assign_confidence_label(s)

    def _infer_related_assets(self, hypothesis: Dict[str, Any]) -> List[str]:
        """
        Essaie d'extraire des tickers/actifs du texte de l'hypothèse
        quand related_assets est vide. Heuristique simple basée sur
        les suites de lettres majuscules, notamment entre parenthèses.
        """
        text = str(hypothesis.get("hypothesis") or "")
        candidates: List[str] = []

        # Tickers entre parenthèses, ex: (CLOU), (LIT), (CNYA)
        for m in re.findall(r"\(([A-Z0-9\-\.]{1,8})\)", text):
            candidates.append(m.strip())

        # Mots tout en majuscules dans le corps du texte (1-6 lettres)
        for m in re.findall(r"\b([A-Z]{2,6})\b", text):
            candidates.append(m.strip())

        # Nettoyage et déduplication
        uniq: List[str] = []
        for c in candidates:
            if c and c not in uniq:
                uniq.append(c)
        return uniq

    def generate_hypotheses_from_kb(
        self,
        consolidated_themes: Dict[str, Any],
        existing_hypotheses: List[Dict[str, Any]],
        backtest_insights: Dict[str, Any] | None = None,
    ) -> List[Dict[str, Any]]:
        """
        Génère des hypothèses globales à partir de buckets thématiques consolidés
        (multi-PDF), sans se limiter à un seul document source.
        """
        # Ne passer que les 10 hypothèses les plus récentes pour éviter le spam
        recent = existing_hypotheses[-10:] if len(existing_hypotheses) > 10 else existing_hypotheses
        context = {
            "consolidated_themes": consolidated_themes,
            "existing_hypotheses": [
                {
                    "theme": h.get("theme"),
                    "hypothesis": h.get("hypothesis"),
                    "status": h.get("status"),
                    "confidence_score": h.get("confidence_score"),
                }
                for h in recent
            ],
        }

        user_content = json.dumps(context, ensure_ascii=False, indent=2)
        if backtest_insights:
            intro = (
                "You are generating global, cross-document investment hypotheses "
                "based on consolidated thematic buckets built from many reviews.\n"
                "Prioritize themes and signals that appear across multiple PDFs.\n"
                "Generate between 4 and 8 high-conviction hypotheses in total, "
                "covering DIFFERENT themes among those provided. Avoid trivial or "
                "marginal ideas.\n\n"
                "Based on past performance, here are lessons to apply when "
                "generating new hypotheses:\n"
                f"{json.dumps(backtest_insights, ensure_ascii=False, indent=2)}\n\n"
                "---\n\n"
                "Here is the consolidated thematic context. "
                "Use it to generate high-conviction, cross-review hypotheses.\n\n"
            )
            user_content = intro + user_content
        else:
            user_content = (
                "You are generating global, cross-document investment hypotheses "
                "based on consolidated thematic buckets built from many reviews.\n"
                "Prioritize themes and signals that appear across multiple PDFs.\n"
                "Generate between 4 and 8 high-conviction hypotheses in total, "
                "covering DIFFERENT themes among those provided. Avoid trivial or "
                "marginal ideas.\n\n"
                "Here is the consolidated thematic context. "
                "Use it to generate high-conviction, cross-review hypotheses.\n\n"
                f"{user_content}"
            )

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]

        response = self.client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.4,
        )
        raw = response.choices[0].message.content or "[]"
        cleaned = self._parse_hypotheses_response(raw)

        if not self._validate_hypotheses(cleaned):
            logger.warning(
                "Global hypotheses lacked specificity; retrying once with stricter instruction."
            )
            retry_content = (
                user_content
                + "\n\nYour previous response lacked specificity. "
                "Please be more concrete and detailed: ensure logic_chain has at least 3 steps, "
                "related_assets at least 2 specific items (tickers, commodities, countries), "
                "and counter_signals at least 2 risks with clear mechanisms."
            )
            response = self.client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": retry_content},
                ],
                temperature=0.4,
            )
            raw = response.choices[0].message.content or "[]"
            cleaned = self._parse_hypotheses_response(raw)

        # Ici, les hypothèses sont multi-revues; on peut marquer ce fait et
        # essayer de remplir related_assets si vide.
        for hyp in cleaned:
            hyp.setdefault("generated_from_review", "multi_review")
            assets = hyp.get("related_assets") or []
            if not assets:
                inferred = self._infer_related_assets(hyp)
                if inferred:
                    hyp["related_assets"] = inferred

        # Calibration identique au flux normal
        calibration_stats = self._load_calibration_stats()
        if calibration_stats:
            try:
                from rich.console import Console
                console = Console()
            except ImportError:
                console = None

            for hyp in cleaned:
                theme = str(hyp.get("theme") or "").strip()
                if not theme or theme not in calibration_stats:
                    hyp["raw_confidence_score"] = float(hyp.get("confidence_score") or 0.0)
                    hyp["calibrated_confidence_score"] = hyp["raw_confidence_score"]
                    hyp["calibration_note"] = "No calibration data for this theme."
                    continue
                theme_stats = calibration_stats[theme]
                calibrated = self.calibrator.calibrate_new_hypothesis(hyp, theme_stats)
                hyp.update(calibrated)
                cal = hyp.get("calibrated_confidence_score")
                if cal is not None:
                    hyp["confidence_score"] = cal
                raw_conf = hyp.get("raw_confidence_score")
                if raw_conf is not None and cal is not None and abs(raw_conf - cal) > 1e-6 and console:
                    console.print(
                        f"[yellow]⚡ Calibration applied for theme: {theme}[/yellow]"
                    )
        else:
            for hyp in cleaned:
                raw_conf = float(hyp.get("confidence_score") or 0.0)
                hyp["raw_confidence_score"] = raw_conf
                hyp["calibrated_confidence_score"] = raw_conf
                hyp["calibration_note"] = "No calibration stats loaded; using raw score."
        self._postprocess_confidence_distribution(cleaned)
        return cleaned

    def generate_hypotheses(
        self,
        thematic_analysis: Dict[str, Any],
        temporal_comparison: Dict[str, Any],
        existing_hypotheses: List[Dict[str, Any]],
        backtest_insights: Dict[str, Any] | None = None,
        source_review_filename: str | None = None,
    ) -> List[Dict[str, Any]]:
        """
        ARCHITECTURAL NOTE:
        The confidence_score produced here measures the quality and solidity
        of the investment reasoning chain. It is NOT a probability that an
        event will occur. It must never be used as input to SPE calculations.
        SPE is calculated separately in spe_calculator.py.
        
        Appelle GPT-4o pour générer de nouvelles hypothèses d'investissement.
        
        Parameters
        ----------
        thematic_analysis:
            Dict des thèmes -> {summary, key_facts, actors, signals}
        temporal_comparison:
            Résultat de TemporalComparator.compare_with_history.
        existing_hypotheses:
            Liste d'hypothèses déjà stockées, pour éviter les doublons.
            Seules les 5 plus récentes sont envoyées au modèle.
        backtest_insights:
            Enseignements des backtests passés (reliable_signal_types, etc.)
            pour guider la génération.
        source_review_filename:
            Nom du fichier de la revue source (ex. "Octogone 69.pdf").
            Enregistré dans generated_from_review pour chaque hypothèse.
        
        Returns
        -------
        List[Dict[str, Any]]:
            Liste de nouvelles hypothèses au format spécifié.
        """
        # Ne passer que les 5 hypothèses les plus récentes pour limiter la taille du prompt
        recent = existing_hypotheses[-5:] if len(existing_hypotheses) > 5 else existing_hypotheses
        context = {
            "thematic_analysis": thematic_analysis,
            "temporal_comparison": temporal_comparison,
            "source_review_filename": source_review_filename,
            "existing_hypotheses": [
                {
                    "theme": h.get("theme"),
                    "hypothesis": h.get("hypothesis"),
                    "status": h.get("status"),
                    "confidence_score": h.get("confidence_score"),
                }
                for h in recent
            ],
        }

        user_content = json.dumps(context, ensure_ascii=False, indent=2)
        if backtest_insights:
            intro = (
                "Based on past performance, here are lessons to apply when "
                "generating new hypotheses:\n"
                f"{json.dumps(backtest_insights, ensure_ascii=False, indent=2)}\n\n"
                "---\n\n"
                "Here is the structured context for this review. "
                "Use it to generate exactly 3 investment hypotheses.\n\n"
            )
            user_content = intro + user_content
        else:
            user_content = (
                "Here is the structured context for this review. "
                "Use it to generate exactly 3 investment hypotheses.\n\n"
                f"{user_content}"
            )

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]

        response = self.client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.4,
        )
        raw = response.choices[0].message.content or "[]"
        cleaned = self._parse_hypotheses_response(raw)

        if not self._validate_hypotheses(cleaned):
            logger.warning(
                "Hypotheses lacked specificity; retrying once with stricter instruction."
            )
            retry_content = (
                user_content
                + "\n\nYour previous response lacked specificity. "
                "Please be more concrete and detailed: ensure logic_chain has at least 3 steps, "
                "related_assets at least 2 specific items (tickers, commodities, countries), "
                "and counter_signals at least 2 risks with clear mechanisms."
            )
            response = self.client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": retry_content},
                ],
                temperature=0.4,
            )
            raw = response.choices[0].message.content or "[]"
            cleaned = self._parse_hypotheses_response(raw)

        for hyp in cleaned:
            if source_review_filename is not None:
                hyp["generated_from_review"] = source_review_filename
            # Si related_assets est vide, tenter d'inférer des tickers
            assets = hyp.get("related_assets") or []
            if not assets:
                inferred = self._infer_related_assets(hyp)
                if inferred:
                    hyp["related_assets"] = inferred

        # Charger les stats de calibration et appliquer si disponible
        calibration_stats = self._load_calibration_stats()
        if calibration_stats:
            try:
                from rich.console import Console
                console = Console()
            except ImportError:
                console = None

            for hyp in cleaned:
                theme = str(hyp.get("theme") or "").strip()
                if not theme or theme not in calibration_stats:
                    hyp["raw_confidence_score"] = float(hyp.get("confidence_score") or 0.0)
                    hyp["calibrated_confidence_score"] = hyp["raw_confidence_score"]
                    hyp["calibration_note"] = "No calibration data for this theme."
                    continue
                theme_stats = calibration_stats[theme]
                calibrated = self.calibrator.calibrate_new_hypothesis(hyp, theme_stats)
                hyp.update(calibrated)
                cal = hyp.get("calibrated_confidence_score")
                if cal is not None:
                    hyp["confidence_score"] = cal
                raw = hyp.get("raw_confidence_score")
                if raw is not None and cal is not None and abs(raw - cal) > 1e-6 and console:
                    console.print(
                        f"[yellow]⚡ Calibration applied for theme: {theme}[/yellow]"
                    )
        else:
            for hyp in cleaned:
                raw = float(hyp.get("confidence_score") or 0.0)
                hyp["raw_confidence_score"] = raw
                hyp["calibrated_confidence_score"] = raw
                hyp["calibration_note"] = "No calibration stats loaded; using raw score."
        self._postprocess_confidence_distribution(cleaned)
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

