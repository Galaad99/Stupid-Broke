"""
Backtester: évalue rétrospectivement si les hypothèses passées
ont été validées, invalidées ou restent en attente.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI

from config import MODEL, OPENAI_API_KEY


class Backtester:
    def __init__(self, base_data_dir: str | os.PathLike | None = None) -> None:
        if base_data_dir is None:
            self.base_data_dir = Path(__file__).resolve().parents[1] / "data"
        else:
            self.base_data_dir = Path(base_data_dir)
        self.kb_dir = self.base_data_dir / "knowledge_base"
        self.kb_dir.mkdir(parents=True, exist_ok=True)

        if not OPENAI_API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY non défini dans l'environnement ou le fichier .env."
            )
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.prompt_path = (
            Path(__file__).resolve().parents[1] / "prompts" / "backtest_evaluation.txt"
        )

    def _load_prompt(self) -> str:
        return self.prompt_path.read_text(encoding="utf-8").strip()

    def _condense_review_for_theme(
        self, review: Dict[str, Any], theme: str
    ) -> Dict[str, Any]:
        """Garder uniquement review_number, review_date, key_facts et signals du thème."""
        themes = review.get("themes") or {}
        if not isinstance(themes, dict):
            return {
                "review_number": review.get("review_number"),
                "review_date": review.get("review_date"),
                "filename": review.get("filename"),
                "key_facts": [],
                "signals": [],
            }
        theme_data = themes.get(theme) or {}
        return {
            "review_number": review.get("review_number"),
            "review_date": review.get("review_date"),
            "filename": review.get("filename"),
            "key_facts": theme_data.get("key_facts") or [],
            "signals": theme_data.get("signals") or [],
        }

    def _infer_source_review_number(
        self, hypothesis: Dict[str, Any], all_reviews: List[Dict[str, Any]]
    ) -> int:
        """
        Infère le numéro de la revue « source » d'une hypothèse.

        Ordre de priorité :
        1. Si l'hypothèse indique `generated_from_review` (ex: "Octogone 72.pdf"),
           on cherche directement la review correspondante dans `all_reviews` et
           on renvoie son `review_number`.
        2. Sinon, on regarde les champs `supporting_signals` et `counter_signals`
           et on récupère les `source` qui correspondent à des `filename` de
           revues connues. On prend alors le plus grand `review_number` parmi
           ces sources, ce qui correspond à la dernière revue utilisée pour
           construire l'hypothèse.
        3. En dernier recours, on retombe sur l'ancienne heuristique : dernière
           revue dont la date `review_date` est <= `created_date` de l'hypothèse.

        Les revues strictement après ce numéro seront considérées comme ultérieures.
        """
        # Construire un index filename -> review_number pour recherche rapide
        index_by_filename: Dict[str, int] = {}
        for r in all_reviews:
            if not isinstance(r, dict):
                continue
            fname = str(r.get("filename") or "").strip()
            if not fname:
                continue
            try:
                index_by_filename[fname] = int(r.get("review_number") or 0)
            except Exception:
                continue

        # 1) Source explicite via generated_from_review
        src = str(hypothesis.get("generated_from_review") or "").strip()
        if src:
            if src in index_by_filename:
                return index_by_filename[src]

        # 2) Chercher dans les sources de signaux (supporting + counter)
        max_from_signals = 0
        for field in ("supporting_signals", "counter_signals"):
            items = hypothesis.get(field) or []
            if not isinstance(items, list):
                continue
            for it in items:
                if not isinstance(it, dict):
                    continue
                s = str(it.get("source") or "").strip()
                if not s:
                    continue
                if s in index_by_filename:
                    num = index_by_filename[s]
                    if num > max_from_signals:
                        max_from_signals = num
        if max_from_signals > 0:
            return max_from_signals

        # 3) Fallback: created_date de l'hypothèse
        created = str(hypothesis.get("created_date") or "")[:10]
        if not created:
            return 0
        candidate = 0
        for r in all_reviews:
            if not isinstance(r, dict):
                continue
            rdate = str(r.get("review_date") or "")
            try:
                rnum = int(r.get("review_number") or 0)
            except Exception:
                continue
            if rdate <= created and rnum > candidate:
                candidate = rnum
        return candidate

    def evaluate_hypothesis(
        self,
        hypothesis: Dict[str, Any],
        subsequent_reviews: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Évalue une hypothèse face aux revues ultérieures.
        Si subsequent_reviews est vide, retourne verdict "pending" sans appeler l'API.
        """
        hid = str(hypothesis.get("id") or "")
        text = str(hypothesis.get("hypothesis") or "")
        created = str(hypothesis.get("created_date") or "")
        theme = str(hypothesis.get("theme") or "")
        logic_chain = hypothesis.get("logic_chain") or []
        original_score = float(hypothesis.get("confidence_score") or 0.0)

        evaluation_date = datetime.utcnow().date().isoformat()

        if not subsequent_reviews:
            return {
                "hypothesis_id": hid,
                "hypothesis_text": text,
                "theme": theme,
                "created_date": created,
                "evaluation_date": evaluation_date,
                "verdict": "pending",
                "confidence_delta": 0.0,
                "evidence_for": [],
                "evidence_against": [],
                "reasoning": "Aucune revue ultérieure disponible pour évaluer cette hypothèse.",
                "reviews_used": [],
            }

        condensed = [
            self._condense_review_for_theme(r, theme) for r in subsequent_reviews
        ]
        reviews_used = [str(c.get("filename") or c.get("review_number", "")) for c in condensed]

        payload = {
            "hypothesis_text": text,
            "logic_chain": logic_chain,
            "theme": theme,
            "subsequent_reviews": condensed,
        }
        prompt = self._load_prompt()
        user_content = json.dumps(payload, ensure_ascii=False, indent=2)

        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": "Evaluate this hypothesis against the subsequent reviews. Return only the JSON object.\n\n"
                    + user_content,
                },
            ],
            temperature=0.2,
        )

        raw = response.choices[0].message.content or "{}"
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            import re
            match = re.search(r"\{[\s\S]*\}", raw)
            data = json.loads(match.group(0)) if match else {}

        verdict = str(data.get("verdict") or "pending").strip().lower()
        if verdict not in ("confirmed", "partially_confirmed", "invalidated", "pending"):
            verdict = "pending"
        confidence_delta = float(data.get("confidence_delta") or 0.0)
        evidence_for = data.get("evidence_for") or []
        evidence_against = data.get("evidence_against") or []
        reasoning = str(data.get("reasoning") or "").strip()
        returned_reviews = data.get("reviews_used") or reviews_used

        if not isinstance(evidence_for, list):
            evidence_for = []
        if not isinstance(evidence_against, list):
            evidence_against = []

        return {
            "hypothesis_id": hid,
            "hypothesis_text": text,
            "theme": theme,
            "created_date": created,
            "evaluation_date": evaluation_date,
            "verdict": verdict,
            "confidence_delta": confidence_delta,
            "evidence_for": evidence_for,
            "evidence_against": evidence_against,
            "reasoning": reasoning,
            "reviews_used": returned_reviews if isinstance(returned_reviews, list) else reviews_used,
        }

    def run_full_backtest(
        self,
        hypotheses: List[Dict[str, Any]],
        all_reviews: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Lance l'évaluation pour toutes les hypothèses actives.
        Pour chaque hypothèse, ne passe que les revues dont le review_number
        est strictement supérieur au numéro de revue source (pas de data leakage).
        """
        active = [
            h
            for h in hypotheses
            if isinstance(h, dict)
            and str(h.get("status") or "").lower() == "active"
        ]
        results = []
        for hyp in active:
            source_num = self._infer_source_review_number(hyp, all_reviews)
            subsequent = [
                r
                for r in all_reviews
                if int(r.get("review_number") or 0) > source_num
            ]
            ev = self.evaluate_hypothesis(hyp, subsequent)
            results.append(ev)
        return results

    def compute_global_stats(
        self, evaluations: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Calcule les statistiques globales sur les évaluations.
        best_performing_themes / worst_performing_themes : on utilise
        la moyenne du confidence_delta par thème (nécessite theme dans l'éval).
        Ici on n'a pas theme dans le résultat d'évaluation, donc on peut
        l'ajouter depuis l'hypothèse ou calculer sans thème. Pour l'instant
        on renvoie des listes vides pour best/worst themes (ou on pourrait
        passer les hypotheses en parallèle pour récupérer le thème).
        """
        total = len(evaluations)
        confirmed = sum(1 for e in evaluations if e.get("verdict") == "confirmed")
        partially_confirmed = sum(
            1 for e in evaluations if e.get("verdict") == "partially_confirmed"
        )
        invalidated = sum(1 for e in evaluations if e.get("verdict") == "invalidated")
        pending = sum(1 for e in evaluations if e.get("verdict") == "pending")

        deltas = [float(e.get("confidence_delta") or 0.0) for e in evaluations]
        avg_delta = sum(deltas) / len(deltas) if deltas else 0.0

        theme_deltas: Dict[str, List[float]] = defaultdict(list)
        for e in evaluations:
            theme = str(e.get("theme") or "")
            if not theme and e.get("hypothesis_id"):
                hid = str(e.get("hypothesis_id") or "")
                theme = hid.split("_")[0] if "_" in hid else "other"
            if not theme:
                theme = "other"
            theme_deltas[theme].append(float(e.get("confidence_delta") or 0.0))

        theme_avg = {
            t: sum(d) / len(d) if d else 0.0
            for t, d in theme_deltas.items()
        }
        sorted_themes = sorted(
            theme_avg.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        best = [t for t, _ in sorted_themes[:5] if theme_avg]
        worst = [t for t, _ in sorted_themes[-5:][::-1] if theme_avg]

        return {
            "total_evaluated": total,
            "confirmed": confirmed,
            "partially_confirmed": partially_confirmed,
            "invalidated": invalidated,
            "pending": pending,
            "average_confidence_delta": round(avg_delta, 4),
            "best_performing_themes": best,
            "worst_performing_themes": worst,
        }

    def save_backtest_results(
        self, results: List[Dict[str, Any]], stats: Dict[str, Any]
    ) -> str:
        """Sauvegarde dans data/knowledge_base/backtest_results.json, retourne le chemin."""
        path = self.kb_dir / "backtest_results.json"
        payload = {
            "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "stats": stats,
            "evaluations": results,
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return str(path)

    def extract_learning_insights(
        self,
        backtest_results: List[Dict[str, Any]],
        calibration_stats: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Appelle GPT-4o pour synthétiser les enseignements des backtests passés.
        Sauvegarde le résultat dans data/knowledge_base/learning_insights.json.
        """
        prompt_path = (
            Path(__file__).resolve().parents[1]
            / "prompts"
            / "learning_insights.txt"
        )
        system_prompt = prompt_path.read_text(encoding="utf-8").strip()

        context = {
            "backtest_evaluations": [
                {
                    "hypothesis_id": e.get("hypothesis_id"),
                    "theme": e.get("theme"),
                    "verdict": e.get("verdict"),
                    "reasoning": e.get("reasoning"),
                    "evidence_for": e.get("evidence_for"),
                    "evidence_against": e.get("evidence_against"),
                    "confidence_delta": e.get("confidence_delta"),
                }
                for e in backtest_results
            ],
            "calibration_stats_by_theme": calibration_stats,
        }
        user_content = json.dumps(context, ensure_ascii=False, indent=2)

        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": "Synthesize learning insights from this backtest and calibration data. Return only the JSON object.\n\n"
                    + user_content,
                },
            ],
            temperature=0.3,
        )

        raw = response.choices[0].message.content or "{}"
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            import re
            match = re.search(r"\{[\s\S]*\}", raw)
            data = json.loads(match.group(0)) if match else {}

        result = {
            "reliable_signal_types": data.get("reliable_signal_types") or [],
            "unreliable_signal_types": data.get("unreliable_signal_types") or [],
            "theme_reliability_ranking": data.get("theme_reliability_ranking") or [],
            "systematic_biases": data.get("systematic_biases") or [],
            "recommended_caution_areas": data.get("recommended_caution_areas") or [],
            "meta_reasoning": str(data.get("meta_reasoning") or "").strip(),
        }

        insights_path = self.kb_dir / "learning_insights.json"
        payload = {
            "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "insights": result,
        }
        insights_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return result


# ---------------------------------------------------------------------------
# ConfidenceCalibrator
# ---------------------------------------------------------------------------

class ConfidenceCalibrator:
    """
    Calibre les scores de confiance des hypothèses à partir des
    résultats de backtest (taux de confirmation par thème).
    """

    def __init__(self, base_data_dir: str | os.PathLike | None = None) -> None:
        if base_data_dir is None:
            self.base_data_dir = Path(__file__).resolve().parents[1] / "data"
        else:
            self.base_data_dir = Path(base_data_dir)
        self.kb_dir = self.base_data_dir / "knowledge_base"
        self.kb_dir.mkdir(parents=True, exist_ok=True)
        self.calibration_path = self.kb_dir / "calibration_stats.json"

    def compute_theme_accuracy(
        self,
        theme: str,
        backtest_results: List[Dict[str, Any]],
        hypotheses: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Pour un thème donné, croise backtest_results et hypotheses pour
        calculer le taux de confirmation et le facteur de calibration.
        """
        hyp_by_id = {str(h.get("id")): h for h in hypotheses if h.get("id")}
        evals_for_theme = [
            e
            for e in backtest_results
            if str(e.get("theme") or "").strip() == theme.strip()
        ]
        if not evals_for_theme:
            return {
                "theme": theme,
                "total_hypotheses": 0,
                "confirmation_rate": 0.0,
                "avg_confidence_at_creation": 0.0,
                "avg_confidence_delta": 0.0,
                "calibration_factor": 1.0,
            }

        confirmed_count = sum(
            1
            for e in evals_for_theme
            if e.get("verdict") in ("confirmed", "partially_confirmed")
        )
        total = len(evals_for_theme)
        confirmation_rate = confirmed_count / total if total else 0.0

        confidences_at_creation: List[float] = []
        deltas: List[float] = []
        for e in evals_for_theme:
            hid = e.get("hypothesis_id")
            hyp = hyp_by_id.get(str(hid)) if hid else None
            if hyp is not None:
                confidences_at_creation.append(
                    float(hyp.get("confidence_score") or 0.0)
                )
            deltas.append(float(e.get("confidence_delta") or 0.0))

        avg_confidence_at_creation = (
            sum(confidences_at_creation) / len(confidences_at_creation)
            if confidences_at_creation
            else 0.0
        )
        avg_confidence_delta = sum(deltas) / len(deltas) if deltas else 0.0

        if avg_confidence_at_creation <= 0:
            calibration_factor = 1.0
        else:
            calibration_factor = confirmation_rate / avg_confidence_at_creation

        return {
            "theme": theme,
            "total_hypotheses": total,
            "confirmation_rate": round(confirmation_rate, 4),
            "avg_confidence_at_creation": round(avg_confidence_at_creation, 4),
            "avg_confidence_delta": round(avg_confidence_delta, 4),
            "calibration_factor": round(calibration_factor, 4),
        }

    def calibrate_new_hypothesis(
        self,
        hypothesis: Dict[str, Any],
        theme_stats: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Applique le calibration_factor au confidence_score brut.
        Si le facteur est entre 0.9 et 1.1, aucun ajustement (modèle bien calibré).
        Ajoute calibrated_confidence_score et calibration_note.
        """
        out = dict(hypothesis)
        raw = float(hypothesis.get("confidence_score") or 0.0)
        factor = float(theme_stats.get("calibration_factor") or 1.0)

        if 0.9 <= factor <= 1.1:
            out["raw_confidence_score"] = raw
            out["calibrated_confidence_score"] = raw
            out["calibration_note"] = (
                "Model well-calibrated for this theme (factor in [0.9, 1.1]); "
                "no adjustment applied."
            )
            return out

        calibrated = raw * factor
        calibrated = max(0.0, min(1.0, calibrated))
        out["raw_confidence_score"] = raw
        out["calibrated_confidence_score"] = round(calibrated, 4)
        if factor < 1:
            out["calibration_note"] = (
                f"Theme historically overconfident (factor={factor}); "
                f"score adjusted {raw:.2f} → {calibrated:.2f}."
            )
        else:
            out["calibration_note"] = (
                f"Theme historically underconfident (factor={factor}); "
                f"score adjusted {raw:.2f} → {calibrated:.2f}."
            )
        return out

    def get_all_theme_calibrations(
        self,
        backtest_results: List[Dict[str, Any]],
        hypotheses: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """
        Calcule compute_theme_accuracy pour tous les thèmes présents
        dans backtest_results, sauvegarde dans calibration_stats.json,
        retourne le dict par thème.
        """
        themes = set()
        for e in backtest_results:
            t = str(e.get("theme") or "").strip()
            if t:
                themes.add(t)

        by_theme: Dict[str, Dict[str, Any]] = {}
        for theme in sorted(themes):
            by_theme[theme] = self.compute_theme_accuracy(
                theme, backtest_results, hypotheses
            )

        payload = {
            "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "by_theme": by_theme,
        }
        self.calibration_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return by_theme
