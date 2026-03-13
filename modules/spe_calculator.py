from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, TypedDict

from openai import OpenAI
from rich.console import Console

from config import MODEL, OPENAI_API_KEY


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
KB_DIR = DATA_DIR / "knowledge_base"
KB_DIR.mkdir(parents=True, exist_ok=True)

SPE_RESULTS_PATH = KB_DIR / "spe_results.json"

console = Console()

# Cache simple pour éviter de relire reviews_history.json à chaque appel
_REVIEWS_CACHE: List[Dict[str, Any]] | None = None


def _get_reviews_history() -> List[Dict[str, Any]]:
    global _REVIEWS_CACHE
    if _REVIEWS_CACHE is not None:
        return _REVIEWS_CACHE
    reviews_path = KB_DIR / "reviews_history.json"
    if not reviews_path.is_file():
        _REVIEWS_CACHE = []
        return _REVIEWS_CACHE
    try:
        data = json.loads(reviews_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            _REVIEWS_CACHE = data
        else:
            _REVIEWS_CACHE = []
    except Exception:
        _REVIEWS_CACHE = []
    return _REVIEWS_CACHE


ImpactType = Literal["increases_probability", "decreases_probability"]


class KeyFact(TypedDict):
    fact: str
    source: str
    impact: ImpactType


class CoverageDetail(TypedDict, total=False):
    relevant_subjects_found: int
    total_facts_used: int
    reviews_covering_topic: int
    most_recent_review: int
    pdf_facts: int
    web_facts: int
    coverage_before_web: float
    coverage_after_web: float


class SPEResult(TypedDict):
    market_id: str
    market_question: str
    market_probability: float
    calculated_at: str
    spe: float
    coverage_score: float
    coverage_detail: CoverageDetail
    spe_rationale: str
    key_facts_used: List[KeyFact]
    key_uncertainty: str
    resolution_signal: str
    divergence_score: float
    divergence_direction: Literal["tool_more_bullish", "market_more_bullish"]
    opportunity_tier: Literal["A", "B", "C", "D"]
    recommended_position: Literal["YES", "NO", "SKIP"]


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _extract_keywords(question: str) -> List[str]:
    """
    Extraction très simple de mots-clés à partir de la question Polymarket.
    - On garde les mots alphanumériques de longueur >= 3.
    - On travaille ensuite en minuscule pour la comparaison.
    """
    import re

    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9']{3,}", question)
    return [t.lower() for t in tokens]


def _subject_matches_keywords(subject: Dict[str, Any], keywords: List[str]) -> bool:
    """
    Vérifie si un bloc de sujet contient au moins un mot-clé dans :
    - son nom
    - son thème
    - les textes de consolidated_facts (si présents)
    """
    if not keywords:
        return False

    haystack_parts: List[str] = []
    name = str(subject.get("subject_name") or "")
    theme = str(subject.get("theme") or "")
    haystack_parts.append(name.lower())
    haystack_parts.append(theme.lower())

    consolidated_facts = subject.get("consolidated_facts") or []
    if isinstance(consolidated_facts, list):
        for f in consolidated_facts:
            text = ""
            if isinstance(f, dict):
                text = str(f.get("fact") or f.get("text") or "")
            else:
                text = str(f)
            if text:
                haystack_parts.append(text.lower())

    haystack = " ".join(haystack_parts)
    return any(k in haystack for k in keywords)


def _extract_fact_records(subject: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Normalise les faits provenant d'un bloc de sujet :
    on essaie d'extraire : fact (texte), source (nom de PDF), review_number (int).
    """
    facts: List[Dict[str, Any]] = []
    consolidated_facts = subject.get("consolidated_facts") or []
    if isinstance(consolidated_facts, list):
        for item in consolidated_facts:
            if isinstance(item, dict):
                fact_text = str(item.get("fact") or item.get("text") or "").strip()
                if not fact_text:
                    continue
                source = str(item.get("source") or "").strip()
                try:
                    rn = int(item.get("review_number") or 0)
                except Exception:
                    rn = 0
                facts.append({"fact": fact_text, "source": source, "review_number": rn})
            else:
                fact_text = str(item).strip()
                if fact_text:
                    facts.append({"fact": fact_text, "source": "", "review_number": 0})
    return facts


def _extract_review_number_from_filename(filename: str) -> int:
    import re

    m = re.search(r"\d+", filename)
    if not m:
        return 0
    try:
        return int(m.group(0))
    except Exception:
        return 0


def _build_facts_from_reviews_for_subject(subject: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Fallback quand un sujet n'a pas de consolidated_facts :
    on balaie reviews_history.json et on extrait les key_facts/signals
    du thème du sujet qui contiennent des mots-clés de son nom.
    """
    reviews = _get_reviews_history()
    if not reviews:
        return []

    subject_name = str(subject.get("subject_name") or "")
    subject_theme = str(subject.get("theme") or "")
    if not subject_theme or not subject_name:
        return []

    name_keywords = _extract_keywords(subject_name)
    if not name_keywords:
        return []

    facts: List[Dict[str, Any]] = []
    for review in reviews:
        themes = review.get("themes") or {}
        if not isinstance(themes, dict) or subject_theme not in themes:
            continue
        theme_data = themes.get(subject_theme) or {}
        key_facts = theme_data.get("key_facts") or []
        signals = theme_data.get("signals") or []
        filename = str(review.get("filename") or "").strip()
        rn = 0
        try:
            rn = int(review.get("review_number") or 0)
        except Exception:
            rn = 0
        if rn <= 0 and filename:
            rn = _extract_review_number_from_filename(filename)

        combined: List[str] = []
        combined.extend([str(f) for f in key_facts])
        combined.extend([str(s) for s in signals])

        for text in combined:
            low = text.lower()
            if any(k in low for k in name_keywords):
                facts.append(
                    {
                        "fact": text,
                        "source": filename,
                        "review_number": rn,
                    }
                )

    return facts


class SPECalculator:
    """
    Calcule le Score de Probabilité Événementielle (SPE) pour un ensemble
    de marchés Polymarket à partir de la base de connaissances de sujets.
    """

    def __init__(self) -> None:
        if not OPENAI_API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY non défini. Impossible d'utiliser SPECalculator."
            )
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.model = MODEL or "gpt-4o-mini"

    # ------------------------------------------------------------------
    # Couverture
    # ------------------------------------------------------------------
    def compute_coverage(
        self, market_question: str, subject_blocks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Détermine à quel point la base de connaissances couvre la question.
        Retourne un dict incluant coverage_score et coverage_detail.
        """
        def _get_subject_id(s: Dict[str, Any]) -> str:
            """
            Essaie de récupérer un identifiant stable pour un sujet.
            On accepte plusieurs conventions possibles pour plus de robustesse.
            """
            return str(
                s.get("subject_id")
                or s.get("id")
                or s.get("subject_name")
                or s.get("name")
                or ""
            )

        def _summarise_last_facts(s: Dict[str, Any], max_facts: int = 3) -> str:
            """
            Construit un court résumé des derniers faits d'un sujet pour le prompt
            de correspondance sémantique.
            """
            fact_records = _extract_fact_records(s)
            if not fact_records:
                fact_records = _build_facts_from_reviews_for_subject(s)
            if not fact_records:
                return "(aucun fait récent disponible)"

            def _sort_key(fr: Dict[str, Any]) -> int:
                try:
                    rn = int(fr.get("review_number") or 0)
                except Exception:
                    rn = 0
                return rn

            ordered = sorted(fact_records, key=_sort_key, reverse=True)
            selected = ordered[:max_facts]
            parts: List[str] = []
            for fr in selected:
                txt = str(fr.get("fact") or "").strip()
                if not txt:
                    continue
                parts.append(txt)
            if not parts:
                return "(aucun fait récent disponible)"
            return " | ".join(parts)

        keywords = _extract_keywords(market_question)

        # -------------------------------
        # Pass 1 — matching par mots-clés
        # -------------------------------
        keyword_relevant_subjects: List[Dict[str, Any]] = [
            s for s in subject_blocks if _subject_matches_keywords(s, keywords)
        ]
        keyword_match_ids = {
            _get_subject_id(s) for s in keyword_relevant_subjects if _get_subject_id(s)
        }

        # -------------------------------
        # Pass 2 — matching sémantique via GPT-4o
        # -------------------------------
        semantic_match_ids: List[str] = []
        relevance_scores: Dict[str, float] = {}

        if len(keyword_relevant_subjects) < 3 and subject_blocks:
            lines: List[str] = []
            count = 0
            for s in subject_blocks:
                if count >= 20:
                    break
                sid = _get_subject_id(s)
                if not sid:
                    continue
                name = str(s.get("subject_name") or s.get("name") or sid)
                summary = _summarise_last_facts(s)
                lines.append(f"{sid} — {name}: {summary}")
                count += 1

            subjects_block = "\n".join(lines) or "(aucun sujet disponible)"

            system_prompt = (
                "You are helping to match a prediction market question "
                "with tracked subjects in a knowledge base. "
                "Your only source of information is the list of subjects and their facts."
            )
            user_prompt = (
                "Given this prediction market question:\n"
                f" '{market_question}'\n\n"
                " And these tracked subjects with their recent facts:\n"
                f"{subjects_block}\n\n"
                " Which subjects contain information that is relevant to \n"
                " estimating the probability of this market question?\n"
                " A subject is relevant if its facts would help a human analyst\n"
                " estimate whether the answer is YES or NO.\n\n"
                " Return only valid JSON:\n"
                "{\n"
                "  'relevant_subject_ids': [str],\n"
                "  'relevance_scores': {subject_id: float},  // 0.0 to 1.0\n"
                "  'reasoning': str\n"
                "}"
            )

            raw_response = ""
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.1,
                )
                raw_response = resp.choices[0].message.content or ""
            except Exception:
                raw_response = ""

            if raw_response:
                sanitized = raw_response.replace("'", '"')
                try:
                    data = json.loads(sanitized)
                except json.JSONDecodeError:
                    try:
                        start = sanitized.index("{")
                        end = sanitized.rindex("}") + 1
                        data = json.loads(sanitized[start:end])
                    except Exception:
                        data = {}

                if isinstance(data, dict):
                    ids = data.get("relevant_subject_ids") or []
                    if isinstance(ids, list):
                        semantic_match_ids = [
                            str(x).strip() for x in ids if str(x).strip()
                        ]
                    raw_scores = data.get("relevance_scores") or {}
                    if isinstance(raw_scores, dict):
                        for sid, val in raw_scores.items():
                            try:
                                relevance_scores[str(sid)] = float(val)
                            except Exception:
                                continue

        semantic_match_set = set(semantic_match_ids)

        subject_by_id: Dict[str, Dict[str, Any]] = {}
        for s in subject_blocks:
            sid = _get_subject_id(s)
            if sid:
                subject_by_id[sid] = s

        final_relevant_subjects: List[Dict[str, Any]] = []
        relevance_weights_by_id: Dict[str, float] = {}

        # Sujets trouvés dans les deux passes
        for sid in keyword_match_ids & semantic_match_set:
            subj = subject_by_id.get(sid)
            if not subj:
                continue
            final_relevant_subjects.append(subj)
            relevance_weights_by_id[sid] = 1.0

        # Sujets trouvés uniquement par mots-clés
        for sid in keyword_match_ids - semantic_match_set:
            subj = subject_by_id.get(sid)
            if not subj:
                continue
            final_relevant_subjects.append(subj)
            relevance_weights_by_id[sid] = 0.8

        # Sujets trouvés uniquement par matching sémantique
        for sid in semantic_match_set - keyword_match_ids:
            subj = subject_by_id.get(sid)
            if not subj:
                continue
            final_relevant_subjects.append(subj)
            relevance_weights_by_id[sid] = 0.7

        relevant_subjects_found = len(final_relevant_subjects)

        all_fact_records: List[Dict[str, Any]] = []
        pdf_facts_count = 0
        web_facts_count = 0
        weighted_facts = 0.0
        for subj in final_relevant_subjects:
            sid = _get_subject_id(subj)
            weight = relevance_weights_by_id.get(sid, 0.8)

            subj_facts = _extract_fact_records(subj)
            if not subj_facts:
                subj_facts = _build_facts_from_reviews_for_subject(subj)

            facts_count = len(subj_facts)
            weighted_facts += facts_count * weight
            all_fact_records.extend(subj_facts)

            # Comptage PDF vs web basé sur source_type quand disponible
            consolidated = subj.get("consolidated_facts") or []
            if isinstance(consolidated, list):
                for item in consolidated:
                    if not isinstance(item, dict):
                        continue
                    fact_text = str(item.get("fact") or item.get("text") or "").strip()
                    if not fact_text:
                        continue
                    source_type = str(item.get("source_type") or "pdf").lower()
                    if source_type == "web":
                        web_facts_count += 1
                    else:
                        pdf_facts_count += 1

        total_facts_used = len(all_fact_records)

        review_numbers = {
            int(fr.get("review_number") or 0)
            for fr in all_fact_records
            if isinstance(fr.get("review_number"), (int, float, str))
        }
        review_numbers = {rn for rn in review_numbers if rn > 0}
        reviews_covering_topic = len(review_numbers)
        most_recent_review = max(review_numbers) if review_numbers else 0

        # Pour le bonus de récence, on a besoin du numéro de revue le plus récent global.
        # Si le fichier reviews_history.json existe, on l'utilise ; sinon, on désactive le bonus.
        last_review_number = 0
        reviews_path = KB_DIR / "reviews_history.json"
        if reviews_path.is_file():
            try:
                reviews_data = json.loads(reviews_path.read_text(encoding="utf-8"))
                if isinstance(reviews_data, list):
                    for r in reviews_data:
                        try:
                            rn = int(r.get("review_number") or 0)
                        except Exception:
                            rn = 0
                        if rn > last_review_number:
                            last_review_number = rn
            except Exception:
                last_review_number = 0

        recency_bonus = 1.0
        if last_review_number and most_recent_review:
            if most_recent_review >= last_review_number - 2:
                recency_bonus = 1.2

        coverage_before_web = (
            min(relevant_subjects_found / 3.0, 1.0) * 0.25
            + min(weighted_facts / 20.0, 1.0) * 0.45
            + min(reviews_covering_topic / 6.0, 1.0) * 0.30
        )
        coverage_score = coverage_before_web * recency_bonus
        coverage_score = float(min(coverage_score, 1.0))

        try:
            console.print(
                "[yellow]Coverage: {k} keyword + {s} semantic matches = {c:.0%}[/yellow]".format(
                    k=len(keyword_match_ids),
                    s=len(semantic_match_set),
                    c=coverage_score,
                )
            )
        except Exception:
            pass

        coverage_detail: CoverageDetail = {
            "relevant_subjects_found": relevant_subjects_found,
            "total_facts_used": total_facts_used,
            "reviews_covering_topic": reviews_covering_topic,
            "most_recent_review": most_recent_review,
            "pdf_facts": pdf_facts_count,
            "web_facts": web_facts_count,
            "coverage_before_web": float(min(max(coverage_before_web, 0.0), 1.0)),
            "coverage_after_web": coverage_score,
        }

        return {
            "coverage_score": coverage_score,
            "coverage_detail": coverage_detail,
            "relevant_subjects": final_relevant_subjects,
            "all_fact_records": all_fact_records,
        }

    # ------------------------------------------------------------------
    # Calcul SPE pour un marché
    # ------------------------------------------------------------------
    def calculate_spe(
        self, market: Dict[str, Any], subject_blocks: List[Dict[str, Any]]
    ) -> SPEResult:
        market_id = str(market.get("id") or "")
        market_question = str(market.get("question") or "")
        market_probability = _safe_float(market.get("probability"), 0.0)
        end_date = str(market.get("end_date") or "")

        coverage_payload = self.compute_coverage(market_question, subject_blocks)
        coverage_score: float = float(coverage_payload["coverage_score"])
        coverage_detail: CoverageDetail = coverage_payload["coverage_detail"]
        relevant_subjects: List[Dict[str, Any]] = coverage_payload["relevant_subjects"]
        all_fact_records: List[Dict[str, Any]] = coverage_payload["all_fact_records"]

        calculated_at = (
            datetime.utcnow().isoformat(timespec="seconds").replace("+00:00", "Z")
        )

        # Si la couverture est très faible, on se contente de refléter le marché
        if coverage_score < 0.15:
            spe = market_probability
            divergence_score = abs(spe - market_probability)
            divergence_direction: Literal[
                "tool_more_bullish", "market_more_bullish"
            ] = "tool_more_bullish" if spe > market_probability else "market_more_bullish"

            result: SPEResult = {
                "market_id": market_id,
                "market_question": market_question,
                "market_probability": market_probability,
                "calculated_at": calculated_at,
                "spe": spe,
                "coverage_score": coverage_score,
                "coverage_detail": coverage_detail,
                "spe_rationale": "Données insuffisantes pour former une opinion",
                "key_facts_used": [],
                "key_uncertainty": "Couverture très limitée de ce sujet dans la base de connaissances.",
                "resolution_signal": "Accumuler davantage de faits et de revues directement liées à cette question.",
                "divergence_score": divergence_score,
                "divergence_direction": divergence_direction,
                "opportunity_tier": "D",
                "recommended_position": "SKIP",
            }
            return result

        # ------------------------------------------------------------------
        # Construction du contexte pour GPT-4o (ordre chronologique + récence)
        # ------------------------------------------------------------------
        def _fact_sort_key(fr: Dict[str, Any]) -> int:
            try:
                return int(fr.get("review_number") or 0)
            except Exception:
                return 0

        all_fact_records_sorted = sorted(all_fact_records, key=_fact_sort_key)
        selected_facts = (
            all_fact_records_sorted
            if len(all_fact_records_sorted) <= 40
            else all_fact_records_sorted[-40:]
        )

        non_zero_reviews = [
            int(fr.get("review_number"))
            for fr in selected_facts
            if fr.get("review_number")
            and isinstance(fr.get("review_number"), (int, float, str))
        ]
        last_review = max(int(r) for r in non_zero_reviews) if non_zero_reviews else 0

        formatted_facts_lines: List[str] = []
        for fr in selected_facts:
            fact_text = str(fr.get("fact") or "").strip()
            if not fact_text:
                continue
            source = str(fr.get("source") or "").strip()
            try:
                rn = int(fr.get("review_number") or 0)
            except Exception:
                rn = 0

            if last_review and rn >= last_review - 3:
                recency_tag = "[RÉCENT]"
            else:
                recency_tag = "[ANCIEN]"

            prefix = f"- {recency_tag} [Revue {rn}] " if rn else f"- {recency_tag} "
            suffix = f" (Source: {source})" if source else ""
            formatted_facts_lines.append(f"{prefix}{fact_text}{suffix}")

        formatted_facts = (
            "\n".join(formatted_facts_lines)
            or "Aucun fait explicite n'a été extrait pour cette question."
        )

        n_reviews = len(
            {
                fr.get("review_number")
                for fr in selected_facts
                if fr.get("review_number")
            }
        )

        system_prompt = (
            "You are a rigorous probabilistic analyst. Your only source "
            "of information is the facts provided. Do not use any external "
            "knowledge.\n\n"
            "Estimate the probability that a specific event occurs by:\n"
            "1. First listing facts that INCREASE the probability (YES evidence)\n"
            "2. Then listing facts that DECREASE the probability (NO evidence)\n"
            "3. Weighing recent facts more heavily than old ones\n"
            "4. Only then giving your final probability estimate\n\n"
            "CALIBRATION SCALE — use this to anchor your estimate:\n"
            "0.05-0.15 : Very unlikely — strong contradicting evidence\n"
            "0.15-0.30 : Unlikely — more evidence against than for\n"
            "0.30-0.45 : Somewhat unlikely — mixed but leaning against\n"
            "0.45-0.55 : Uncertain — genuinely unclear from the data\n"
            "0.55-0.70 : Somewhat likely — mixed but leaning for\n"
            "0.70-0.85 : Likely — more evidence for than against\n"
            "0.85-0.95 : Very likely — strong supporting evidence\n\n"
            "Avoid clustering estimates between 0.55-0.75. If evidence is "
            "mixed, stay close to 0.50. Only go above 0.75 if evidence is "
            "clearly and consistently supportive."
        )

        user_prompt = f"""
MARKET QUESTION: '{market_question}'
Resolves YES or NO by {end_date}.

FACTS (chronological, [RÉCENT] = last 4 weeks):
{formatted_facts}

Step 1 — List the facts that suggest YES (increase probability):
Step 2 — List the facts that suggest NO (decrease probability):
Step 3 — Are recent facts pointing in a consistent direction?
Step 4 — Give your final SPE estimate.

Return only valid JSON:
{{
  'yes_evidence': [{{'fact': str, 'source': str, 'weight': float}}],
  'no_evidence': [{{'fact': str, 'source': str, 'weight': float}}],
  'recent_trend': 'supporting' | 'contradicting' | 'mixed',
  'spe': float,
  'spe_rationale': str,
  'key_uncertainty': str,
  'resolution_signal': str
}}
""".strip()

        raw_response = ""
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
            )
            raw_response = resp.choices[0].message.content or ""
        except Exception:
            raw_response = ""

        # Valeurs par défaut prudentes en cas d'erreur de parsing
        spe_value = market_probability
        spe_rationale = (
            "Impossible de parser la réponse du modèle, SPE aligné sur le marché."
        )
        key_facts_used: List[KeyFact] = []
        key_uncertainty = (
            "Incertitude élevée sur la capacité à interpréter correctement les faits."
        )
        resolution_signal = (
            "Accumuler davantage de faits structurés liés à cette question."
        )

        if raw_response:
            sanitized = raw_response.replace("'", '"')
            try:
                data = json.loads(sanitized)
            except json.JSONDecodeError:
                try:
                    start = sanitized.index("{")
                    end = sanitized.rindex("}") + 1
                    data = json.loads(sanitized[start:end])
                except Exception:
                    data = {}

            if isinstance(data, dict):
                spe_value = max(
                    0.0, min(1.0, _safe_float(data.get("spe"), market_probability))
                )
                spe_rationale = str(
                    data.get("spe_rationale") or spe_rationale
                ).strip()

                parsed_kf: List[KeyFact] = []

                yes_evidence = data.get("yes_evidence") or []
                if isinstance(yes_evidence, list):
                    for item in yes_evidence:
                        if not isinstance(item, dict):
                            continue
                        fact_text = str(item.get("fact") or "").strip()
                        if not fact_text:
                            continue
                        source = str(item.get("source") or "").strip()
                        parsed_kf.append(
                            {
                                "fact": fact_text,
                                "source": source,
                                "impact": "increases_probability",
                            }
                        )

                no_evidence = data.get("no_evidence") or []
                if isinstance(no_evidence, list):
                    for item in no_evidence:
                        if not isinstance(item, dict):
                            continue
                        fact_text = str(item.get("fact") or "").strip()
                        if not fact_text:
                            continue
                        source = str(item.get("source") or "").strip()
                        parsed_kf.append(
                            {
                                "fact": fact_text,
                                "source": source,
                                "impact": "decreases_probability",
                            }
                        )

                key_facts_used = parsed_kf

                key_uncertainty = str(
                    data.get("key_uncertainty") or key_uncertainty
                ).strip()
                resolution_signal = str(
                    data.get("resolution_signal") or resolution_signal
                ).strip()

        # SPE stability check : tirer vers 0.50 si la couverture est limitée
        if coverage_score < 0.30:
            adjusted_spe = spe_value * coverage_score + 0.50 * (1.0 - coverage_score)
            spe_value = adjusted_spe
            if "Estimation ajustée vers 0.50" not in spe_rationale:
                spe_rationale = (
                    spe_rationale.rstrip(".")
                    + " — Estimation ajustée vers 0.50 en raison d'une couverture limitée."
                )

        spe = float(spe_value)
        divergence_score = abs(spe - market_probability)
        divergence_direction: Literal[
            "tool_more_bullish", "market_more_bullish"
        ] = "tool_more_bullish" if spe > market_probability else "market_more_bullish"

        # Recommandation de position
        if spe > market_probability + 0.15:
            recommended_position: Literal["YES", "NO", "SKIP"] = "YES"
        elif spe < market_probability - 0.15:
            recommended_position = "NO"
        else:
            recommended_position = "SKIP"

        # Opportunity tier avec garde de couverture
        if coverage_score < 0.25:
            if divergence_score > 0.20:
                opportunity_tier: Literal["A", "B", "C", "D"] = "C"
            else:
                opportunity_tier = "D"
        else:
            if divergence_score > 0.30 and coverage_score > 0.60:
                opportunity_tier = "A"
            elif divergence_score > 0.20 and coverage_score > 0.40:
                opportunity_tier = "B"
            elif divergence_score > 0.10:
                opportunity_tier = "C"
            else:
                opportunity_tier = "D"

        result: SPEResult = {
            "market_id": market_id,
            "market_question": market_question,
            "market_probability": market_probability,
            "calculated_at": calculated_at,
            "spe": spe,
            "coverage_score": coverage_score,
            "coverage_detail": coverage_detail,
            "spe_rationale": spe_rationale,
            "key_facts_used": key_facts_used,
            "key_uncertainty": key_uncertainty,
            "resolution_signal": resolution_signal,
            "divergence_score": divergence_score,
            "divergence_direction": divergence_direction,
            "opportunity_tier": opportunity_tier,
            "recommended_position": recommended_position,
        }
        return result

    # ------------------------------------------------------------------
    # Pipeline complet SPE
    # ------------------------------------------------------------------
    def run_full_spe_analysis(
        self, markets: List[Dict[str, Any]], subject_blocks: List[Dict[str, Any]]
    ) -> List[SPEResult]:
        results: List[SPEResult] = []
        for m in markets:
            question = str(m.get("question") or "")
            console.print(f"[blue]⟳ SPE: {question[:50]}...[/blue]")
            spe_result = self.calculate_spe(m, subject_blocks)
            console.print(
                "[green]✓ SPE={spe:.0%} | Market={prob:.0%} | Coverage={cov:.0%} | Tier={tier}[/green]".format(
                    spe=spe_result["spe"],
                    prob=spe_result["market_probability"],
                    cov=spe_result["coverage_score"],
                    tier=spe_result["opportunity_tier"],
                )
            )
            results.append(spe_result)

        # Tri par tier puis par divergence
        def sort_key(r: SPEResult) -> tuple[int, float]:
            tier = str(r.get("opportunity_tier") or "D").upper()
            tier_rank = {"A": 0, "B": 1, "C": 2, "D": 3}.get(tier, 3)
            return (tier_rank, -float(r.get("divergence_score") or 0.0))

        results_sorted: List[SPEResult] = sorted(results, key=sort_key)

        # Sauvegarde brute des résultats SPE
        SPE_RESULTS_PATH.write_text(
            json.dumps(results_sorted, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return results_sorted


def get_spe_summary_stats(spe_results: List[SPEResult]) -> Dict[str, Any]:
    total = len(spe_results)
    tier_counts = {"A": 0, "B": 0, "C": 0, "D": 0}
    sum_coverage = 0.0
    sum_divergence = 0.0
    skipped_low_coverage = 0

    for r in spe_results:
        tier = str(r.get("opportunity_tier") or "D").upper()
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        cov = _safe_float(r.get("coverage_score"), 0.0)
        div = _safe_float(r.get("divergence_score"), 0.0)
        sum_coverage += cov
        sum_divergence += div
        if cov < 0.25:
            skipped_low_coverage += 1

    avg_coverage = sum_coverage / total if total else 0.0
    avg_divergence = sum_divergence / total if total else 0.0

    return {
        "total_analyzed": total,
        "tier_a": tier_counts.get("A", 0),
        "tier_b": tier_counts.get("B", 0),
        "tier_c": tier_counts.get("C", 0),
        "tier_d": tier_counts.get("D", 0),
        "avg_coverage": avg_coverage,
        "avg_divergence": avg_divergence,
        "skipped_low_coverage": skipped_low_coverage,
    }

