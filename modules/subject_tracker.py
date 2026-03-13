from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from openai import OpenAI
import streamlit as st

from config import OPENAI_API_KEY


SUBJECT_GPT_MODEL = "gpt-4o-mini"

_client: OpenAI | None = None


def _get_client() -> OpenAI | None:
    global _client
    if _client is not None:
        return _client
    if not OPENAI_API_KEY:
        st.error(
            "OPENAI_API_KEY est manquant. Impossible d'analyser le contenu des sujets."
        )
        return None
    _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


def _ensure_subject_id(subject_block: Dict[str, Any]) -> str:
    sid = str(subject_block.get("id") or "").strip()
    if sid:
        return sid
    name = str(subject_block.get("subject_name") or "")
    theme = str(subject_block.get("theme") or "")
    base = f"{theme}-{name}" if theme else name
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", base.strip().lower()).strip("-")
    if not slug:
        slug = "subject"
    subject_block["id"] = slug
    return slug


def get_subject_summary_per_review(
    subject_block: Dict[str, Any], review: Dict[str, Any]
) -> List[str]:
    """
    Retourne une liste de bullet points décrivant uniquement
    les éléments de cette revue qui concernent le sujet donné.
    Résultat mis en cache dans st.session_state.
    """
    subject_name = str(subject_block.get("subject_name") or "").strip()
    if not subject_name:
        return []

    subject_id = _ensure_subject_id(subject_block)
    review_number = int(review.get("review_number") or 0)
    cache_key = f"summary_{subject_id}_{review_number}"

    cached = st.session_state.get(cache_key)
    if isinstance(cached, list):
        return [str(b) for b in cached]

    client = _get_client()
    if client is None:
        return []

    thematic_analysis = review.get("themes") or {}
    try:
        analysis_str = json.dumps(
            thematic_analysis, ensure_ascii=False, indent=2
        )
    except TypeError:
        analysis_str = str(thematic_analysis)

    prompt = (
        f"Étant donné ce sujet : '{subject_name}'\n"
        "Et l'analyse thématique de cette revue (au format JSON) :\n"
        f"{analysis_str}\n\n"
        "Extrait et résume en 3 à 5 points de type bullet uniquement les informations "
        "qui se rapportent directement à ce sujet.\n"
        "Réponds STRICTEMENT en français, même si le texte original est en anglais ou dans une autre langue. "
        "Traduits les éléments nécessaires.\n"
        "Sois spécifique et concis. Chaque bullet doit être une phrase complète.\n"
        "Si rien dans la revue n'est pertinent pour ce sujet, renvoie une liste vide.\n"
        'Renvoie uniquement du JSON valide : {"bullets": [str]}'
    )

    try:
        resp = client.chat.completions.create(
            model=SUBJECT_GPT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        raw = resp.choices[0].message.content or ""
    except Exception as e:
        st.warning(f"Erreur lors de l'analyse du contenu pertinent : {e}")
        return []

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not m:
            st.warning("La réponse du modèle pour la revue n'est pas un JSON valide.")
            return []
        parsed = json.loads(m.group(0))

    bullets_raw = parsed.get("bullets") if isinstance(parsed, dict) else None
    if not isinstance(bullets_raw, list):
        bullets: List[str] = []
    else:
        bullets = [str(b).strip() for b in bullets_raw if str(b).strip()]

    st.session_state[cache_key] = bullets
    return bullets


def get_subject_synthesis(
    subject_block: Dict[str, Any], reviews: List[Dict[str, Any]]
) -> str:
    """
    Produit un paragraphe de synthèse (3-5 phrases) en français
    sur l'ensemble des informations liées à ce sujet dans les revues.
    Résultat mis en cache dans st.session_state.
    """
    subject_name = str(subject_block.get("subject_name") or "").strip()
    if not subject_name:
        return ""

    subject_id = _ensure_subject_id(subject_block)
    cache_key = f"synthesis_{subject_id}"
    cached = st.session_state.get(cache_key)
    if isinstance(cached, str) and cached.strip():
        return cached

    client = _get_client()
    if client is None:
        return ""

    review_numbers = sorted(set(int(r) for r in subject_block.get("review_numbers", []) if r))
    if not review_numbers:
        return ""

    # Collecter des "faits" sous forme de bullet points par revue
    evidence: List[Dict[str, Any]] = []
    reviews_by_number = {
        int(r.get("review_number") or 0): r for r in reviews
    }
    for rn in review_numbers:
        review = reviews_by_number.get(rn)
        if not review:
            continue
        bullets = get_subject_summary_per_review(subject_block, review)
        for b in bullets:
            evidence.append({"review_number": rn, "bullet": b})

    if not evidence:
        # Rien de réellement consolidé à synthétiser
        st.session_state[cache_key] = ""
        return ""

    try:
        evidence_str = json.dumps(
            evidence, ensure_ascii=False, indent=2
        )
    except TypeError:
        evidence_str = str(evidence)

    prompt = (
        f"En te basant sur l'ensemble de ces faits concernant le sujet '{subject_name}', "
        "collectés à travers plusieurs revues d'actualité "
        "(la liste JSON contient des bullet points et leurs numéros de revue associés) :\n"
        f"{evidence_str}\n\n"
        "Rédige une synthèse concise de 3 à 5 phrases en français expliquant la situation "
        "d'ensemble, son évolution et son état actuel.\n"
        "Reste factuel et indique clairement quels numéros de revue soutiennent chaque point.\n"
        "Renvoie uniquement du texte brut (pas de JSON)."
    )

    try:
        resp = client.chat.completions.create(
            model=SUBJECT_GPT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        synthesis = (resp.choices[0].message.content or "").strip()
    except Exception as e:
        st.warning(f"Erreur lors de la synthèse du sujet : {e}")
        return ""

    st.session_state[cache_key] = synthesis
    return synthesis

