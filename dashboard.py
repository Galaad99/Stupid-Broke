from __future__ import annotations

import json
import os
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import plotly.express as px
import plotly.graph_objects as go
from openai import OpenAI
import streamlit as st
import yfinance as yf

from config import OPENAI_API_KEY
from modules.backtester import Backtester
from modules.knowledge_store import KnowledgeStore
from modules import subject_tracker
from modules.web_ingester import get_last_web_ingestion_stats


DATA_DIR = Path("data")
KB_DIR = DATA_DIR / "knowledge_base"
REPORTS_DIR = DATA_DIR / "reports"
POLYMARKET_PATH = KB_DIR / "polymarket_analysis.json"
WEB_INGESTION_LOG_PATH = KB_DIR / "web_ingestion_log.json"

THEMES = [
    "Geopolitics",
    "Economics",
    "Energy & Commodities",
    "Technology",
    "Military & Defense",
    "Financial Markets",
    "Industrial Transformation",
]

SUBJECT_MODEL = "gpt-4o-mini"

_openai_client: OpenAI | None = None


def _get_openai_client() -> OpenAI | None:
    global _openai_client
    if _openai_client is not None:
        return _openai_client
    if not OPENAI_API_KEY:
        st.error(
            "OPENAI_API_KEY est manquant. Impossible d'extraire les sujets pour l'onglet Tendances."
        )
        return None
    _openai_client = OpenAI(api_key=OPENAI_API_KEY)
    return _openai_client

# ---------------------------------------------------------------------------
# Backend (unchanged)
# ---------------------------------------------------------------------------

def set_page() -> None:
    st.set_page_config(
        layout="wide",
        page_title="Newsflow Analyst",
        page_icon="📡",
    )


def inject_css() -> None:
    st.markdown(
        """
        <style>
        /* Dark theme base */
        .stApp { background-color: #0f1117; }
        [data-testid="stHeader"] { background: #0f1117 !important; }
        [data-testid="stToolbar"] { background: #0f1117 !important; }
        .stTabs [data-baseweb="tab-list"] {
            background: #1a1d27 !important;
            border-radius: 8px;
            padding: 4px;
            gap: 4px;
        }
        .stTabs [data-baseweb="tab"] {
            background: transparent !important;
            color: #9ca3af !important;
            border-radius: 6px;
        }
        .stTabs [aria-selected="true"] {
            background: #c9a84c !important;
            color: #0f1117 !important;
        }
        /* Card block */
        .card-block {
            background: #1a1d27;
            border: 1px solid #2d323e;
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 16px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.2);
        }
        .metric-card {
            background: #1a1d27;
            border: 1px solid #2d323e;
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            box-shadow: 0 2px 8px rgba(0,0,0,0.2);
        }
        .metric-value { color: #c9a84c; font-size: 1.8rem; font-weight: 700; }
        .metric-label { color: #9ca3af; font-size: 0.85rem; margin-top: 4px; }
        .badge { display: inline-block; padding: 4px 10px; border-radius: 20px; font-size: 0.75rem; margin-right: 6px; }
        .badge-theme { background: #2d323e; color: #c9a84c; }
        .badge-active { background: rgba(76,175,80,0.2); color: #4caf50; }
        .badge-weakened { background: rgba(244,67,54,0.2); color: #f44336; }
        .badge-confirmed { background: rgba(76,175,80,0.2); color: #4caf50; }
        .empty-state {
            background: #1a1d27;
            border: 1px dashed #2d323e;
            border-radius: 12px;
            padding: 48px 24px;
            text-align: center;
            color: #9ca3af;
        }
        /* Subject list */
        .subject-card {
            background: #1a1d27;
            border-radius: 10px;
            padding: 10px 12px;
            margin-bottom: 8px;
            border: 1px solid #2d323e;
        }
        .subject-card.selected {
            border-color: #c9a84c;
            box-shadow: 0 0 0 1px rgba(201,168,76,0.4);
        }
        .subject-name {
            font-weight: 600;
            color: #e5e7eb;
            font-size: 0.95rem;
            margin-bottom: 6px;
        }
        .subject-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 4px;
        }
        .subject-badge {
            background: #c9a84c;
            color: #111827;
            border-radius: 999px;
            padding: 2px 8px;
            font-size: 0.7rem;
            font-weight: 600;
        }
        /* Timeline */
        .timeline-wrapper {
            margin-top: 8px;
        }
        .timeline-item {
            position: relative;
            padding-left: 26px;
            margin-bottom: 18px;
        }
        .timeline-item::before {
            content: "";
            position: absolute;
            left: 10px;
            top: 0;
            bottom: -6px;
            border-left: 2px dashed #c9a84c;
            opacity: 0.5;
        }
        .timeline-card {
            background: #1a1d27;
            border-radius: 12px;
            border-left: 3px solid #c9a84c;
            padding: 14px 16px;
        }
        .timeline-header {
            font-weight: 600;
            color: #e5e7eb;
            font-size: 0.95rem;
            margin-bottom: 6px;
        }
        .timeline-facts {
            color: #d1d5db;
            font-size: 0.86rem;
            margin-bottom: 8px;
        }
        .timeline-meta {
            color: #6b7280;
            font-size: 0.78rem;
        }
        /* Hide Streamlit clutter */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        [data-testid="stDecoration"] { display: none; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_json_list(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    return data


def load_json(path: Path) -> Dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_polymarket_analysis() -> Dict[str, Any] | None:
    return load_json(POLYMARKET_PATH)


def extract_review_number(filename: str) -> int:
    m = re.search(r"\d+", filename)
    if not m:
        return 0
    try:
        return int(m.group(0))
    except ValueError:
        return 0


def load_reviews() -> List[Dict[str, Any]]:
    reviews_path = KB_DIR / "reviews_history.json"
    reviews = load_json_list(reviews_path)
    for r in reviews:
        if "review_number" not in r:
            r["review_number"] = extract_review_number(str(r.get("filename", "")))
    reviews.sort(key=lambda x: int(x.get("review_number") or 0))
    return reviews


def _build_theme_payload_for_subjects(
    theme: str, reviews: List[Dict[str, Any]]
) -> str:
    """
    Construit un texte compact listant, pour un thème donné,
    les faits clés et signaux par numéro de revue.
    """
    lines: List[str] = []
    for review in reviews:
        themes = review.get("themes") or {}
        if not isinstance(themes, dict) or theme not in themes:
            continue
        theme_data = themes.get(theme, {}) or {}
        rn = int(review.get("review_number") or 0)
        key_facts = theme_data.get("key_facts") or []
        signals = theme_data.get("signals") or []
        if not key_facts and not signals:
            continue
        lines.append(f"Revue {rn}:")
        if key_facts:
            for k in key_facts:
                lines.append(f"- Fait clé: {str(k)}")
        if signals:
            for s in signals:
                lines.append(f"- Signal: {str(s)}")
        lines.append("")
    return "\n".join(lines).strip()


def _get_subjects_for_theme(
    theme: str, reviews: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Appelle GPT pour extraire les sujets d'un thème et met en cache
    le résultat dans st.session_state.
    """
    cache_key = f"subject_clusters_{theme}"
    if cache_key in st.session_state:
        cached = st.session_state.get(cache_key) or []
        if isinstance(cached, list):
            return cached

    client = _get_openai_client()
    if client is None:
        return []

    payload = _build_theme_payload_for_subjects(theme, reviews)
    if not payload:
        return []

    prompt = (
        "À partir de ces faits clés et signaux issus de plusieurs revues d'actualité "
        f"sur le thème « {theme} », identifie les sujets ou fils narratifs récurrents et distincts.\n"
        "Pour chaque sujet, fournis :\n"
        "- un nom court (3 à 5 mots maximum, dans la même langue que le contenu)\n"
        "- les numéros de revue où il apparaît\n"
        "Renvoie uniquement du JSON valide :\n"
        "[{\n"
        '  "subject_name": str,\n'
        '  "review_numbers": [int],\n'
        '  "first_appearance": int\n'
        "}]\n"
        "Trie par nombre d'apparitions décroissant.\n\n"
        "Voici les revues, regroupées par numéro de revue :\n\n"
        f"{payload}"
    )

    try:
        response = client.chat.completions.create(
            model=SUBJECT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        raw = response.choices[0].message.content or ""
    except Exception as e:
        st.warning(f"Impossible d'extraire les sujets pour ce thème : {e}")
        return []

    subjects: List[Dict[str, Any]] = []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", raw, flags=re.DOTALL)
        if not m:
            st.warning("La réponse du modèle pour les sujets n'est pas un JSON valide.")
            return []
        parsed = json.loads(m.group(0))

    if isinstance(parsed, list):
        for item in parsed:
            if not isinstance(item, dict):
                continue
            name = str(item.get("subject_name") or "").strip()
            if not name:
                continue
            raw_rn = item.get("review_numbers") or []
            if not isinstance(raw_rn, list):
                continue
            review_numbers: List[int] = []
            for r in raw_rn:
                try:
                    review_numbers.append(int(r))
                except Exception:
                    continue
            if not review_numbers:
                continue
            first = item.get("first_appearance")
            try:
                first_int = int(first)
            except Exception:
                first_int = min(review_numbers)

            subject_block: Dict[str, Any] = {
                "subject_name": name,
                "review_numbers": sorted(set(review_numbers)),
                "first_appearance": first_int,
                "theme": theme,
            }
            subjects.append(subject_block)

    # Tri par nombre d'apparitions décroissant, puis par première apparition croissante
    subjects.sort(
        key=lambda s: (-len(s.get("review_numbers") or []), s.get("first_appearance", 0))
    )
    st.session_state[cache_key] = subjects
    return subjects


def load_hypotheses() -> List[Dict[str, Any]]:
    hypos_path = KB_DIR / "hypotheses.json"
    return load_json_list(hypos_path)


def load_backtest_results() -> Tuple[List[Dict[str, Any]] | None, Dict[str, Any] | None]:
    path = KB_DIR / "backtest_results.json"
    data = load_json(path)
    if not data:
        return None, None
    return data.get("evaluations"), data.get("stats")


def load_learning_insights() -> Dict[str, Any] | None:
    """Charge les insights de backtest si disponibles."""
    path = KB_DIR / "learning_insights.json"
    data = load_json(path)
    if not data:
        return None
    insights = data.get("insights")
    return insights if isinstance(insights, dict) else None


def empty_state(msg: str | None = None) -> None:
    msg = msg or (
        "Aucune revue analysée pour l'instant. "
        "Lancez : `python main.py --pdf data/pdfs/votre_revue.pdf`"
    )
    st.markdown(
        f'<div class="empty-state">' + msg + "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Chart helpers (dark theme)
# ---------------------------------------------------------------------------

def _chart_layout() -> Dict[str, Any]:
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#1a1d27",
        font=dict(color="#e5e7eb", family="sans-serif"),
        margin=dict(t=40, b=40, l=50, r=30),
        xaxis=dict(gridcolor="#2d323e", zerolinecolor="#2d323e"),
        yaxis=dict(gridcolor="#2d323e", zerolinecolor="#2d323e"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#9ca3af")),
    )


# ---------------------------------------------------------------------------
# TAB 1 — Vue générale
# ---------------------------------------------------------------------------

def _dominant_theme(reviews: List[Dict[str, Any]]) -> str:
    theme_fact_counts: Dict[str, int] = {}
    for review in reviews:
        themes = review.get("themes") or {}
        if not isinstance(themes, dict):
            continue
        for theme_name, content in themes.items():
            key_facts = content.get("key_facts") or []
            theme_fact_counts[theme_name] = theme_fact_counts.get(theme_name, 0) + len(key_facts)
    if not theme_fact_counts:
        return "—"
    return max(theme_fact_counts.items(), key=lambda x: x[1])[0]


def tab_overview() -> None:
    reviews = load_reviews()
    hypos = load_hypotheses()
    poly = load_polymarket_analysis()

    if not reviews:
        empty_state()
        return

    total_reviews = len(reviews)
    active_hypos = [h for h in hypos if str(h.get("status", "")).lower() in {"active", "weakened"}]
    total_active = len(active_hypos)
    most_recent = max(reviews, key=lambda r: int(r.get("review_number") or 0))
    most_recent_date = most_recent.get("review_date") or "N/A"
    dominant = _dominant_theme(reviews)

    # Compter opportunités Polymarket Tier A+B
    tier_ab = 0
    if poly and isinstance(poly.get("results"), list):
        for r in poly["results"]:
            tier = str(r.get("opportunity_tier") or "").upper()
            if tier in {"A", "B"}:
                tier_ab += 1

    # 5 metric cards
    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        (c1, "Revues analysées", str(total_reviews)),
        (c2, "Hypothèses actives", str(total_active)),
        (c3, "Thème dominant", dominant),
        (c4, "Dernière revue", most_recent_date),
    ]
    for col, label, value in cards:
        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{value}</div>'
                f'<div class="metric-label">{label}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    with c5:
        color = "#ffd60a" if tier_ab > 0 else "#9ca3af"
        clickable = tier_ab > 0
        if clickable:
            if st.button(
                f"Opportunités Polymarket\n{tier_ab}",
                help="Voir les divergences Polymarket (Tier A + B)",
            ):
                st.session_state["selected_tab"] = "polymarket"
        st.markdown(
            f'<div class="metric-card" style="cursor:pointer;">'
            f'<div class="metric-value" style="color:{color};">{tier_ab}</div>'
            f'<div class="metric-label">Opportunités Polymarket</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Bar: intensité par thème
    theme_fact_counts: Dict[str, int] = {}
    for review in reviews:
        themes = review.get("themes") or {}
        if not isinstance(themes, dict):
            continue
        for theme_name, content in themes.items():
            key_facts = content.get("key_facts") or []
            theme_fact_counts[theme_name] = theme_fact_counts.get(theme_name, 0) + len(key_facts)

    review_numbers = [int(r.get("review_number") or 0) for r in reviews]
    theme_counts = [len(r.get("themes") or {}) if isinstance(r.get("themes"), dict) else 0 for r in reviews]

    col_left, col_right = st.columns(2)
    with col_left:
        if theme_fact_counts:
            fig_bar = go.Figure(
                data=[go.Bar(x=list(theme_fact_counts.keys()), y=list(theme_fact_counts.values()), marker_color="#c9a84c")],
                layout=go.Layout(**_chart_layout(), title="Intensité par thème", xaxis_title="Thème", yaxis_title="Faits clés"),
            )
            fig_bar.update_layout(height=360)
            st.plotly_chart(fig_bar, use_container_width=True)
    with col_right:
        if review_numbers:
            fig_line = go.Figure(
                data=[go.Scatter(x=review_numbers, y=theme_counts, mode="lines+markers", line=dict(color="#c9a84c", width=2))],
                layout=go.Layout(**_chart_layout(), title="Complexité des revues dans le temps", xaxis_title="Numéro de revue", yaxis_title="Nombre de thèmes"),
            )
            fig_line.update_layout(height=360)
            st.plotly_chart(fig_line, use_container_width=True)

    # ------------------------------------------------------------------
    # Bloc "Sources de données" — Ingestion web
    # ------------------------------------------------------------------
    st.markdown("<br>", unsafe_allow_html=True)
    c_sources_left, c_sources_right = st.columns([0.5, 0.5])
    with c_sources_left:
        st.markdown(
            """
            <div class="card-block">
              <div style="font-weight:600;color:#e5e7eb;margin-bottom:4px;">
                📡 Ingestion web
              </div>
            """,
            unsafe_allow_html=True,
        )
        stats = get_last_web_ingestion_stats()
        if not stats:
            st.markdown(
                """
                <div style="color:#9ca3af;font-size:0.85rem;margin-bottom:8px;">
                  Aucune ingestion web enregistrée. Lancez une première ingestion pour enrichir les sujets avec Reuters, Bloomberg et FT.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            last_run = str(stats.get("last_run") or "—")
            facts_added = int(stats.get("facts_added") or 0)
            sources = stats.get("sources") or {}
            reuters_an = int((sources.get("reuters") or {}).get("analyzed") or 0)
            bloom_an = int((sources.get("bloomberg") or {}).get("analyzed") or 0)
            ft_an = int((sources.get("ft") or {}).get("analyzed") or 0)

            st.markdown(
                f"""
                <div style="color:#9ca3af;font-size:0.85rem;margin-bottom:4px;">
                  Dernière exécution : <span style="color:#e5e7eb;">{last_run}</span>
                </div>
                <div style="color:#e5e7eb;font-size:0.9rem;margin-bottom:6px;">
                  {facts_added} faits ajoutés lors de la dernière ingestion
                </div>
                <div style="color:#9ca3af;font-size:0.8rem;margin-bottom:8px;">
                  Sources actives : Reuters • Bloomberg • FT
                </div>
                """,
                unsafe_allow_html=True,
            )

            def _progress_row(label: str, current: int, max_val: int = 20) -> str:
                blocks = min(max(current, 0), max_val)
                filled = int(max_val * (blocks / max_val)) if max_val else 0
                bar = "█" * filled + "░" * (max_val - filled)
                return f"<div style='font-size:0.8rem;color:#d1d5db;margin-bottom:3px;'>{label} <span style='color:#9ca3af;'>{bar} {current} articles analysés</span></div>"

            st.markdown(
                _progress_row("Reuters", reuters_an)
                + _progress_row("Bloomberg", bloom_an)
                + _progress_row("FT", ft_an),
                unsafe_allow_html=True,
            )

        if st.button("🔄 Lancer l'ingestion maintenant"):
            import os as _os

            with st.spinner("Lancement de python main.py --ingest-web ..."):
                _ = _os.system("python main.py --ingest-web")
            st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# TAB 2 — Tendances
# ---------------------------------------------------------------------------

def tab_trends() -> None:
    reviews = load_reviews()
    if not reviews:
        empty_state()
        return

    theme = st.radio("Thème", THEMES, horizontal=True, label_visibility="collapsed")

    # Filtrer rapidement les revues contenant ce thème
    theme_reviews = []
    for r in reviews:
        themes = r.get("themes") or {}
        if isinstance(themes, dict) and theme in themes:
            theme_reviews.append(r)

    if not theme_reviews:
        empty_state("Ce thème n'apparaît dans aucune revue pour l'instant.")
        return

    subjects = _get_subjects_for_theme(theme, reviews)
    if not subjects:
        empty_state("Aucun sujet distinct détecté pour ce thème pour l'instant.")
        return

    sort_mode = st.radio(
        "Tri des sujets",
        ["Plus fréquents", "Plus récents"],
        horizontal=True,
        key=f"subject_sort_{theme}",
    )

    # Gestion de la sélection du sujet
    subject_names = [s["subject_name"] for s in subjects]
    selected_key = f"selected_subject_{theme}"
    if selected_key not in st.session_state or st.session_state[selected_key] not in subject_names:
        st.session_state[selected_key] = subject_names[0]

    col_left, col_right = st.columns([0.35, 0.65])

    # ------------------------------------------------------------------
    # Colonne gauche : liste des sujets
    # ------------------------------------------------------------------
    with col_left:
        st.markdown(f"### Sujets détectés — {theme}")

        # Appliquer le tri demandé
        if sort_mode == "Plus fréquents":
            ordered_subjects = sorted(
                subjects,
                key=lambda s: (-len(s.get("review_numbers") or []), s.get("first_appearance", 0)),
            )
        else:
            ordered_subjects = sorted(
                subjects,
                key=lambda s: max(s.get("review_numbers") or [0]),
                reverse=True,
            )

        # Heuristique simple de tendance par sujet (pour la liste)
        def _compute_subject_trend_label(review_numbers: List[int]) -> Tuple[str, str]:
            if not review_numbers:
                return "⏺️ Peu de données", "neutral"
            rns = sorted(set(int(r) for r in review_numbers))
            appearances = len(rns)
            if appearances >= 3 and rns[-1] - rns[-3] == 2:
                return "📈 En accélération", "growing"
            if appearances >= 2 and rns[-1] == rns[-2] + 1:
                return "➡️ Stable", "stable"
            if appearances >= 3 and rns[-1] - rns[0] >= 3:
                return "📉 S'estompe", "fading"
            return "➡️ Stable", "stable"

        # Radio pour la sélection + cartes visuelles
        selected_name = st.radio(
            "Sujet",
            [s["subject_name"] for s in ordered_subjects],
            index=[s["subject_name"] for s in ordered_subjects].index(
                st.session_state[selected_key]
            ),
            label_visibility="collapsed",
            key=f"subject_radio_{theme}",
        )
        st.session_state[selected_key] = selected_name

        st.markdown("<div>", unsafe_allow_html=True)
        for subj in ordered_subjects:
            name = subj["subject_name"]
            rns = subj.get("review_numbers") or []
            is_selected = name == selected_name
            classes = "subject-card selected" if is_selected else "subject-card"
            badges_html = "".join(
                f'<span class="subject-badge">n°{rn}</span>' for rn in rns
            )
            trend_text, _trend_code = _compute_subject_trend_label(rns)
            st.markdown(
                f"""
                <div class="{classes}">
                    <div class="subject-name">{name}</div>
                    <div class="subject-badges">{badges_html}</div>
                    <div style="color:#9ca3af;font-size:0.8rem;margin-top:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                        {trend_text}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # Colonne droite : timeline du sujet sélectionné
    # ------------------------------------------------------------------
    with col_right:
        selected_name = st.session_state.get(selected_key)
        selected_subject = next(
            (s for s in subjects if s["subject_name"] == selected_name), None
        )

        if not selected_subject:
            empty_state("← Sélectionnez un sujet pour voir sa fiche chronologique")
            return

        subject_rns = sorted(selected_subject.get("review_numbers") or [])
        if not subject_rns:
            empty_state("← Sélectionnez un sujet pour voir sa fiche chronologique")
            return

        first_appearance = selected_subject.get("first_appearance") or subject_rns[0]
        last_appearance = max(subject_rns)
        n_reviews = len(subject_rns)

        st.markdown(f"### {selected_subject['subject_name']}")

        # ------------------------------------------------------------------
        # Timeline détaillée : revues où le sujet apparaît
        # ------------------------------------------------------------------
        reviews_by_number = {
            int(r.get("review_number") or 0): r for r in theme_reviews
        }
        timeline_entries = []
        for rn in subject_rns:
            review = reviews_by_number.get(rn)
            if not review:
                continue
            themes = review.get("themes") or {}
            if not isinstance(themes, dict) or theme not in themes:
                continue
            theme_data = themes.get(theme, {}) or {}
            with st.spinner("Analyse du contenu pertinent..."):
                bullets = subject_tracker.get_subject_summary_per_review(
                    {**selected_subject}, review
                )
            actors = theme_data.get("actors") or []
            actors_clean = [str(a).strip() for a in actors if str(a).strip()]
            top_actors = actors_clean[:3]
            extra_actors = max(len(actors_clean) - len(top_actors), 0)
            actors_text = ", ".join(top_actors) if top_actors else "—"
            if extra_actors > 0:
                actors_text += f" +{extra_actors}"
            timeline_entries.append(
                {
                    "review_number": rn,
                    "review_date": review.get("review_date") or "",
                    "bullets": bullets[:3] if isinstance(bullets, list) else bullets,
                    "actors_text": actors_text,
                    "facts_count": len(bullets),
                }
            )

        if not timeline_entries:
            empty_state("Aucune revue détaillée disponible pour ce sujet.")
            return

        timeline_entries.sort(key=lambda x: x["review_number"])

        # Déterminer la tendance à partir de l'intensité
        x_vals = [e["review_number"] for e in timeline_entries]
        y_vals = [e["facts_count"] for e in timeline_entries]
        trend_label = "➡️ Stable"
        trend_code = "stable"
        if len(y_vals) >= 2:
            diff = y_vals[-1] - y_vals[0]
            if diff > 0:
                trend_label = "📈 En accélération"
                trend_code = "growing"
            elif diff < 0:
                trend_label = "📉 S'estompe"
                trend_code = "fading"
            else:
                trend_label = "➡️ Stable"
                trend_code = "stable"
        else:
            trend_label = "⏺️ Peu de données"
            trend_code = "neutral"

        # ------------------------------------------------------------------
        # Carte de synthèse "Ce qu'il faut retenir"
        # ------------------------------------------------------------------
        with st.spinner("Synthèse du sujet..."):
            synthesis = subject_tracker.get_subject_synthesis(
                {**selected_subject}, theme_reviews
            )
        oneliner_key = f"oneliner_{selected_subject.get('theme','')}_{selected_subject['subject_name']}"
        if oneliner_key in st.session_state:
            one_liner = st.session_state[oneliner_key]
        else:
            text = str(synthesis or "").strip()
            # Extraire la première phrase pour une synthèse courte
            m = re.split(r"(?<=[.!?])\s+", text)
            one_liner = m[0] if m and m[0] else text
            st.session_state[oneliner_key] = one_liner

        total_facts = sum(e["facts_count"] for e in timeline_entries)
        st.markdown(
            f"""
            <div class="card-block" style="border-color:#c9a84c;margin-bottom:16px;">
              <div style="font-weight:600;color:#e5e7eb;margin-bottom:6px;">
                Ce qu'il faut retenir
              </div>
              <div style="color:#f9fafb;font-size:0.94rem;margin-bottom:10px;">
                {one_liner}
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:8px;font-size:0.78rem;color:#d1d5db;">
                <span class="badge" style="background:#111827;color:#e5e7eb;">📚 {total_facts} faits accumulés</span>
                <span class="badge" style="background:#111827;color:#e5e7eb;">🗓 {n_reviews} revues</span>
                <span class="badge" style="background:#111827;color:#e5e7eb;">{trend_label}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="timeline-wrapper">', unsafe_allow_html=True)
        latest_rn = max(x_vals) if x_vals else None
        # Afficher d'abord les revues les plus récentes
        for e in reversed(timeline_entries):
            if e["bullets"]:
                items_list = []
                for b in e["bullets"]:
                    text = str(b)
                    text_low = text.lower()
                    # Heuristique visuelle : si la bullet contient une source web explicite,
                    # on l'affiche en gris clair avec un badge.
                    if any(src in text for src in ["[Reuters]", "[Bloomberg]", "[FT]"]):
                        web_badge = ""
                        if "[Reuters]" in text:
                            web_badge = "<span style='margin-left:6px;padding:1px 6px;border-radius:999px;background:#111827;color:#9ca3af;font-size:0.7rem;'>Reuters</span>"
                        elif "[Bloomberg]" in text:
                            web_badge = "<span style='margin-left:6px;padding:1px 6px;border-radius:999px;background:#111827;color:#9ca3af;font-size:0.7rem;'>Bloomberg</span>"
                        elif "[FT]" in text:
                            web_badge = "<span style='margin-left:6px;padding:1px 6px;border-radius:999px;background:#111827;color:#9ca3af;font-size:0.7rem;'>FT</span>"
                        clean = text.replace("[Reuters]", "").replace("[Bloomberg]", "").replace("[FT]", "").strip()
                        items_list.append(
                            f"<li style='color:#c0c0c0;'>&rarr; {clean}{web_badge}</li>"
                        )
                    else:
                        # Par défaut : style "PDF" classique
                        items_list.append(f"<li>&rarr; {text}</li>")
                facts_html = f"<ul>{''.join(items_list)}</ul>"
                context_line = (
                    f"Thème : {theme} — {len(e['bullets'])} faits clés dans cette revue sur ce sujet"
                )
                message_html = ""
            else:
                facts_html = ""
                context_line = ""
                message_html = (
                    "<div style='color:#6b7280;font-size:0.8rem;'>"
                    "Ce sujet est mentionné dans cette revue mais sans développement spécifique identifié."
                    "</div>"
                )
            is_latest = latest_rn is not None and e["review_number"] == latest_rn
            latest_badge = (
                "<span style='margin-left:8px;padding:2px 8px;border-radius:999px;"
                "background:linear-gradient(90deg,#fbbf24,#eab308);color:#111827;"
                "font-size:0.72rem;font-weight:600;'>Dernière revue</span>"
            ) if is_latest else ""
            st.markdown(
                f"""
                <div class="timeline-item">
                  <div class="timeline-card">
                    <div class="timeline-header">
                      🗓 Octogone {e["review_number"]} — {e["review_date"]}{latest_badge}
                    </div>
                    <div class="timeline-facts">
                      {facts_html}
                    </div>
                    <div class="timeline-meta">
                      {e["actors_text"]} • {len(e["bullets"])} faits clés
                    </div>
                    <div style="margin-top:4px;color:#6b7280;font-size:0.8rem;">
                      {context_line}
                    </div>
                    {message_html}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

        # Graphique d'intensité du sujet dans le temps (barres + ligne de tendance)
        avg_val = sum(y_vals) / len(y_vals) if y_vals else 0.0
        bar_colors = [
            "#fbbf24" if x == x_vals[-1] else "#4b5563"
            for x in x_vals
        ]
        fig_subject = go.Figure()
        fig_subject.add_trace(
            go.Bar(
                x=x_vals,
                y=y_vals,
                marker_color=bar_colors,
                name="Faits par revue",
            )
        )
        if len(x_vals) >= 2:
            fig_subject.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="lines",
                    line=dict(color="#c9a84c", width=2),
                    name="Tendance",
                )
            )
        if y_vals:
            fig_subject.add_hline(
                y=avg_val,
                line_dash="dash",
                line_color="#9ca3af",
                annotation_text="Moyenne",
                annotation_position="top left",
            )
        fig_subject.update_layout(
            **_chart_layout(),
            title="Intensité du sujet — faits clés par revue",
            xaxis_title="Numéro de revue",
            yaxis_title="Nombre de faits liés",
            height=280,
            showlegend=False,
        )
        st.plotly_chart(fig_subject, use_container_width=True)

        # ------------------------------------------------------------------
        # Signal d'alerte en bas de colonne
        # ------------------------------------------------------------------
        if trend_code == "growing" and n_reviews >= 3:
            # Comptage des hypothèses actives liées à ce thème
            hypos = load_hypotheses()
            related_active = [
                h
                for h in hypos
                if str(h.get("theme") or "") == selected_subject.get("theme")
                and str(h.get("status") or "").lower() == "active"
            ]
            n_hypos = len(related_active)
            if st.markdown(
                f"""
                <div class="card-block" style="border-color:#facc15;background:linear-gradient(135deg,rgba(250,204,21,0.08),rgba(17,24,39,1));margin-top:12px;">
                  <div style="font-weight:650;color:#facc15;margin-bottom:4px;">
                    ⚡ Sujet en accélération
                  </div>
                  <div style="color:#e5e7eb;font-size:0.9rem;margin-bottom:8px;">
                    Ce sujet apparaît dans {n_reviews} revues consécutives et s'intensifie.
                    Il est potentiellement lié à {n_hypos} hypothèses d'investissement actives.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            ):
                pass
            if st.button("Voir les hypothèses →", key=f"see_hypos_{selected_subject['subject_name']}"):
                st.session_state["selected_tab"] = "investissements"


# ---------------------------------------------------------------------------
# TAB 3 — Investissements
# ---------------------------------------------------------------------------

def tab_investments() -> None:
    hypos = load_hypotheses()
    if not hypos:
        empty_state()
        return

    # Préparer un mapping filename -> date de revue pour enrichir les sources
    reviews = load_reviews()
    review_dates_by_filename = {
        str(r.get("filename")): str(r.get("review_date") or "") for r in reviews
    }

    themes_available = sorted({str(h.get("theme", "")) for h in hypos if h.get("theme")})
    row = st.columns([3, 1])
    with row[0]:
        theme_filter = st.multiselect("Thème(s)", themes_available, default=themes_available, label_visibility="collapsed")
    with row[1]:
        min_conf = st.slider("Confiance min.", 0.0, 1.0, 0.0, 0.05, label_visibility="collapsed")

    filtered = [h for h in hypos if (not theme_filter or str(h.get("theme", "")) in theme_filter) and float(h.get("confidence_score") or 0) >= min_conf]
    if not filtered:
        empty_state("Aucune hypothèse ne correspond aux filtres.")
        return

    for h in filtered:
        status = str(h.get("status", "active")).lower()
        status_class = "badge-active" if status == "active" else "badge-weakened" if status == "weakened" else "badge-confirmed"
        raw = float(h.get("raw_confidence_score") or h.get("confidence_score") or 0)
        cal = float(h.get("calibrated_confidence_score") or h.get("confidence_score") or 0)
        conf_display = f"{cal:.2f}" if raw == cal else f"{cal:.2f} (calibré, brut {raw:.2f})"

        hypothesis_text = str(h.get("hypothesis", "") or "")

        st.markdown(
            f'<div class="card-block">'
            f'<div style="font-size:1.15rem;font-weight:600;color:#e5e7eb;line-height:1.4;">{hypothesis_text}</div>'
            f'<div style="margin-top:8px;">'
            f'<span class="badge badge-theme">{h.get("theme", "")}</span>'
            f'<span class="badge {status_class}">● {status}</span>'
            f"</div>"
            f'<div style="margin-top:10px;font-size:0.9rem;color:#9ca3af;">Confiance : {conf_display}</div>'
            f'<div style="background:#2d323e;border-radius:6px;height:8px;margin-top:4px;overflow:hidden;">'
            f'<div style="background:linear-gradient(90deg,#f44336 0%,#ff9800 50%,#4caf50 100%);width:{cal*100:.0f}%;height:100%;"></div>'
            f"</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Pourquoi ?"):
            col_expl, col_chart = st.columns([3, 2])

            with col_expl:
                # Section 1 — Raisonnement
                logic = h.get("logic_chain") or []
                if logic:
                    st.markdown("**Raisonnement**")
                    for i, item in enumerate(logic, 1):
                        if isinstance(item, dict):
                            step_text = str(item.get("step", "") or "")
                            source_text = str(item.get("source", "") or "")
                        else:
                            step_text = str(item)
                            source_text = str(h.get("generated_from_review", "") or "")
                        src_date = review_dates_by_filename.get(source_text) or ""
                        if src_date:
                            source_display = f"{source_text} — {src_date}"
                        else:
                            source_display = source_text
                        st.markdown(
                            f"""
                            <div style="margin-bottom: 10px;">
                              <strong>{i}.</strong> {step_text}<br>
                              <span style="color: #888; font-size: 0.8em; font-style: italic;">
                                Source : {source_display}
                              </span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    st.markdown("<hr style='border-color:#1f2933;border-top-width:1px;' />", unsafe_allow_html=True)

                # Section 2 — Signaux favorables
                supporting = h.get("supporting_signals") or []
                if supporting:
                    st.markdown("**Signaux favorables**")
                    for item in supporting:
                        if isinstance(item, dict):
                            signal_text = str(item.get("signal", "") or "")
                            source_text = str(item.get("source", "") or "")
                        else:
                            signal_text = str(item)
                            source_text = str(h.get("generated_from_review", "") or "")
                        src_date = review_dates_by_filename.get(source_text) or ""
                        if src_date:
                            source_display = f"{source_text} — {src_date}"
                        else:
                            source_display = source_text
                        st.markdown(
                            f"""
                            <div style="margin-bottom: 8px;">
                              <span style="color:#4caf50">✅</span> {signal_text}<br>
                              <span style="color: #888; font-size: 0.8em; font-style: italic;">
                                Source : {source_display}
                              </span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    st.markdown("<hr style='border-color:#1f2933;border-top-width:1px;' />", unsafe_allow_html=True)

                # Section 3 — Risques et contre-signaux
                counters = h.get("counter_signals") or []
                if counters:
                    st.markdown("**Risques et contre-signaux**")
                    for item in counters:
                        if isinstance(item, dict):
                            signal_text = str(item.get("signal", "") or "")
                            source_text = str(item.get("source", "") or "")
                        else:
                            signal_text = str(item)
                            source_text = str(h.get("generated_from_review", "") or "")
                        src_date = review_dates_by_filename.get(source_text) or ""
                        if src_date:
                            source_display = f"{source_text} — {src_date}"
                        else:
                            source_display = source_text
                        st.markdown(
                            f"""
                            <div style="margin-bottom: 8px;">
                              <span style="color:#f44336">❌</span> {signal_text}<br>
                              <span style="color: #888; font-size: 0.8em; font-style: italic;">
                                Source : {source_display}
                              </span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    st.markdown("<hr style='border-color:#1f2933;border-top-width:1px;' />", unsafe_allow_html=True)

                # Section 4 — Actifs concernés
                sectors = h.get("related_sectors") or []
                assets = h.get("related_assets") or []
                if sectors or assets:
                    st.markdown("**Actifs concernés**")
                    tags_html = "<div style='display:flex;flex-wrap:wrap;gap:6px;margin-top:4px;'>"
                    for s in sectors:
                        tags_html += (
                            "<span style='padding:3px 8px;border-radius:999px;background:#1f2933;"
                            "color:#9ca3af;font-size:0.8rem;border:1px solid #374151;'>"
                            f"{s}"
                            "</span>"
                        )
                    for a in assets:
                        # Heuristique simple: les tickers courts en majuscules en badge accentué
                        text = str(a)
                        is_ticker = text.isupper() and 1 <= len(text) <= 6
                        bg = "#1b2838" if is_ticker else "#111827"
                        color = "#fbbf24" if is_ticker else "#e5e7eb"
                        border = "#fbbf24" if is_ticker else "#374151"
                        tags_html += (
                            "<span style='padding:3px 8px;border-radius:999px;"
                            f"background:{bg};color:{color};font-size:0.8rem;border:1px solid {border};'>"
                            f"{text}"
                            "</span>"
                        )
                    tags_html += "</div>"
                    st.markdown(tags_html, unsafe_allow_html=True)

            with col_chart:
                # Section 5 — Cours sur 6 mois pour le premier ticker détecté
                main_ticker: str | None = None
                # 1) Priorité aux related_assets structurés
                for a in assets:
                    text = str(a).strip()
                    if text and text.isupper() and 1 <= len(text) <= 8:
                        main_ticker = text
                        break
                # 2) Fallback: extraire un ticker directement du texte de l'hypothèse
                if main_ticker is None:
                    # Cherche un ticker entre parenthèses, ex: (CLOU), (XRP), (EWC)
                    m = re.search(r"\(([A-Z0-9\-\.]{1,8})\)", hypothesis_text)
                    if m:
                        main_ticker = m.group(1).strip()
                    else:
                        # Sinon, prend le premier mot tout en majuscules (2-8 lettres)
                        m2 = re.search(r"\b([A-Z]{2,8})\b", hypothesis_text)
                        if m2:
                            main_ticker = m2.group(1).strip()

                if main_ticker:
                    try:
                        import datetime as _dt

                        end = _dt.datetime.now(_dt.timezone.utc).date()
                        start = end - _dt.timedelta(days=180)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            data = yf.download(
                                main_ticker,
                                start=start.isoformat(),
                                end=end.isoformat(),
                                progress=False,
                                auto_adjust=True,
                            )

                        if data.empty or "Close" not in data:
                            st.info(
                                f"Impossible de récupérer l'historique de {main_ticker} sur Yahoo Finance."
                            )
                        else:
                            # On force ici une série 1D, même si yfinance
                            # renvoie parfois un DataFrame ou un MultiIndex.
                            import pandas as _pd

                            closes_raw = data["Close"]
                            if isinstance(closes_raw, _pd.DataFrame):
                                closes = closes_raw.iloc[:, 0]
                            else:
                                closes = closes_raw
                            closes = closes.dropna()
                            if closes.empty:
                                st.info(
                                    f"Aucune donnée de clôture disponible pour {main_ticker} sur les 6 derniers mois."
                                )
                            else:
                                # Calcul de la performance sur la période (6 mois)
                                perf_6m = (closes.iloc[-1] / closes.iloc[0] - 1.0) * 100.0
                                color = "#16a34a" if perf_6m >= 0 else "#ef4444"
                                sign = "+" if perf_6m >= 0 else ""
                                st.markdown(
                                    "**📈 Cours sur 6 mois** "
                                    f"<span style='color:{color};font-weight:600;font-size:0.95rem;'>"
                                    f"{sign}{perf_6m:.1f}%</span>",
                                    unsafe_allow_html=True,
                                )

                                # Nouvelle méthode : utiliser les charts Streamlit
                                # avec un DataFrame simple Date / Close, en
                                # forçant bien des colonnes 1D.
                                df = _pd.DataFrame(
                                    {
                                        "Date": _pd.to_datetime(closes.index),
                                        "Close": closes.values.ravel(),
                                    }
                                ).set_index("Date")

                                if df.empty:
                                    st.info(
                                        f"Aucune donnée exploitable pour {main_ticker} sur les 6 derniers mois."
                                    )
                                else:
                                    st.line_chart(
                                        df,
                                        use_container_width=True,
                                    )

                                    yahoo_url = f"https://finance.yahoo.com/quote/{main_ticker}"
                                    st.markdown(
                                        f"<div style='margin-top:4px;font-size:0.85rem;'>"
                                        f"<a href='{yahoo_url}' target='_blank' style='color:#60a5fa;'>"
                                        f"Voir sur Yahoo Finance ({main_ticker})</a>"
                                        f"</div>",
                                        unsafe_allow_html=True,
                                    )
                    except Exception as e:
                        st.info(
                            f"Le graphique de prix pour {main_ticker} n'a pas pu être chargé ({e})."
                        )


# ---------------------------------------------------------------------------
# TAB 4 — Back-testing
# ---------------------------------------------------------------------------

def tab_backtest() -> None:
    evaluations, stats = load_backtest_results()

    if not evaluations and not stats:
        st.markdown(
            '<div class="empty-state">'
            "<p>Aucun backtest n'a encore été exécuté.</p>"
            "<p>Lancez un backtest pour évaluer les hypothèses passées.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        if st.button("Lancer le back-testing", type="primary"):
            with st.spinner("Backtest en cours…"):
                try:
                    store = KnowledgeStore()
                    hypotheses = store.get_hypotheses()
                    reviews = store.get_all_reviews()
                    if not hypotheses or not reviews:
                        st.warning("Aucune hypothèse ou revue en base. Ajoutez des analyses avant de lancer un backtest.")
                    else:
                        backtester = Backtester()
                        results = backtester.run_full_backtest(hypotheses, reviews)
                        stats = backtester.compute_global_stats(results)
                        backtester.save_backtest_results(results, stats)
                        try:
                            backtester.get_all_theme_calibrations(results, hypotheses)
                        except Exception:
                            pass
                        st.success(f"Backtest terminé — {len(results)} évaluations enregistrées.")
                        st.rerun()
                except Exception as e:
                    st.error(f"Erreur lors du backtest : {e}")
        return

    evals = evaluations or []
    st_ = stats or {}

    # Bandeau d'explication
    st.markdown(
        """
        <div style='background:#1c1c1e; border-radius:12px;
                    padding:16px 20px; margin-bottom:24px;'>
          <p style='color:#f5f5f7; font-size:0.95rem; margin:0;'>
            Le back-testing évalue si les hypothèses passées
            se sont avérées justes, en cherchant des preuves
            dans les revues suivantes et dans les données de marché.
          </p>
          <p style='color:#a1a1a6; font-size:0.8rem; margin:8px 0 0;'>
            ⚠️ Ces résultats ne valident pas la qualité des
            investissements — ils mesurent la justesse de
            l'analyse géopolitique et économique.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -------------------------------
    # Ligne 1 — Validation textuelle
    # -------------------------------
    st.markdown("#### Validation textuelle (revues suivantes)")
    c1, c2, c3, c4 = st.columns(4)
    for col, (label, key) in [
        (c1, ("✅ Confirmées", "confirmed")),
        (c2, ("⚠️ Partielles", "partially_confirmed")),
        (c3, ("❌ Invalidées", "invalidated")),
        (c4, ("⏳ En attente", "pending")),
    ]:
        with col:
            val = (
                st_.get(key, 0)
                if isinstance(st_.get(key), int)
                else sum(1 for e in evals if e.get("verdict") == key)
            )
            st.markdown(
                f'<div class="metric-card"><div class="metric-value">{val}</div>'
                f'<div class="metric-label">{label}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<hr />", unsafe_allow_html=True)

    # -------------------------------
    # Ligne 2 — Validation marché
    # -------------------------------
    st.markdown("#### Validation marché (Yahoo Finance)")
    m1, m2, m3, m4 = st.columns(4)
    # On attend éventuellement un champ market_verdict sur les évaluations
    def _market_count(target: str) -> int:
        return sum(
            1
            for e in evals
            if str(e.get("market_verdict") or "").lower() == target
        )

    metrics_market = [
        (m1, "✅ Validées", "validated"),
        (m2, "⚠️ Mixtes", "mixed"),
        (m3, "❌ Invalidées", "invalidated"),
        (m4, "🔒 Trop récentes", "too_recent"),
    ]
    for col, label, key in metrics_market:
        with col:
            val = _market_count(key)
            st.markdown(
                f'<div class="metric-card"><div class="metric-value">{val}</div>'
                f'<div class="metric-label">{label}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # -------------------------------
    # Leçons apprises
    # -------------------------------
    hypos = load_hypotheses()
    insights = load_learning_insights()
    if insights:
        st.markdown("### Ce que l'outil a appris")
        col_l, col_r = st.columns(2)
        reliable = insights.get("reliable_signal_types") or []
        unreliable = insights.get("unreliable_signal_types") or []
        with col_l:
            st.markdown("**Signaux fiables**")
            if reliable:
                for s_type in reliable:
                    st.markdown(f"- ✅ {s_type}")
            else:
                st.markdown("_Pas encore de signaux clairement fiables._")
        with col_r:
            st.markdown("**Signaux à éviter**")
            if unreliable:
                for s_type in unreliable:
                    st.markdown(f"- ❌ {s_type}")
            else:
                st.markdown("_Pas encore de signaux clairement à éviter._")

        theme_ranking = insights.get("theme_reliability_ranking") or []
        if isinstance(theme_ranking, list) and theme_ranking:
            themes = []
            rates = []
            colors = []
            for item in theme_ranking:
                if isinstance(item, dict):
                    theme_name = str(item.get("theme") or "")
                    rate = float(item.get("confirmation_rate") or 0.0)
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    theme_name = str(item[0])
                    rate = float(item[1])
                else:
                    continue
                if not theme_name:
                    continue
                themes.append(theme_name)
                rates.append(rate)
                if rate > 0.6:
                    colors.append("#22c55e")
                elif rate > 0.4:
                    colors.append("#f97316")
                else:
                    colors.append("#ef4444")

            if themes:
                fig_themes = go.Figure(
                    data=[
                        go.Bar(
                            x=rates,
                            y=themes,
                            orientation="h",
                            marker_color=colors,
                        )
                    ],
                    layout=go.Layout(
                        **_chart_layout(),
                        title="Thèmes classés par fiabilité",
                        xaxis_title="Taux de confirmation",
                        yaxis_title="Thème",
                        height=320,
                    ),
                )
                st.plotly_chart(fig_themes, use_container_width=True)

    hyp_by_id = {str(h.get("id")): h for h in hypos if h.get("id")}

    # Nuage Confiance vs résultat global
    scores = []
    outcomes = []
    for e in evals:
        h = hyp_by_id.get(str(e.get("hypothesis_id")))
        if h:
            scores.append(float(h.get("confidence_score") or 0))
        else:
            scores.append(0)
        v = e.get("verdict", "pending")
        outcomes.append(
            {
                "confirmed": 1,
                "partially_confirmed": 0.5,
                "invalidated": 0,
                "pending": 0.25,
            }.get(v, 0.25)
        )
    if scores and outcomes:
        fig_scatter = go.Figure(
            data=[
                go.Scatter(
                    x=scores,
                    y=outcomes,
                    mode="markers",
                    marker=dict(
                        size=10,
                        color=outcomes,
                        colorscale=[[0, "#f44336"], [0.5, "#ff9800"], [1, "#4caf50"]],
                    ),
                )
            ],
            layout=go.Layout(
                **_chart_layout(),
                title="Score de confiance vs résultat",
                xaxis_title="Confiance à la création",
                yaxis_title="Résultat (0=invalidé, 1=confirmé)",
                height=320,
            ),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    # Filtres et tri
    st.markdown("### Évaluations d'hypothèses")
    search = st.text_input("Rechercher une hypothèse", "", label_visibility="collapsed")
    sort_mode = st.selectbox(
        "Tri",
        ["Plus récentes", "Meilleures confirmations", "Plus surprenantes"],
        label_visibility="collapsed",
    )

    def _textual_score(verdict: str) -> float:
        return {
            "confirmed": 1.0,
            "partially_confirmed": 0.6,
            "pending": 0.4,
            "invalidated": 0.0,
        }.get(verdict, 0.4)

    filtered_evals = [
        e
        for e in evals
        if not search
        or search.lower() in str(e.get("hypothesis_text", "")).lower()
        or search.lower() in str(e.get("theme", "")).lower()
    ]

    if sort_mode == "Plus récentes":
        filtered_evals.sort(
            key=lambda e: str(e.get("evaluation_date") or ""),
            reverse=True,
        )
    elif sort_mode == "Meilleures confirmations":
        filtered_evals.sort(
            key=lambda e: _textual_score(str(e.get("verdict") or "")),
            reverse=True,
        )
    else:  # Plus surprenantes
        filtered_evals.sort(
            key=lambda e: abs(float(e.get("confidence_delta") or 0.0)),
            reverse=True,
        )

    verdict_badge = {
        "confirmed": ("✅ Confirmée", "#16a34a"),
        "partially_confirmed": ("⚠️ Partielle", "#f97316"),
        "invalidated": ("❌ Invalidée", "#ef4444"),
        "pending": ("⏳ En attente", "#9ca3af"),
    }

    market_badge_map = {
        "validated": ("✅ Validée", "#16a34a"),
        "mixed": ("⚠️ Mixte", "#f97316"),
        "invalidated": ("❌ Invalidée", "#ef4444"),
        "too_recent": ("🔒 Trop récente", "#3b82f6"),
    }

    for e in filtered_evals:
        v = str(e.get("verdict", "pending"))
        vb_text, vb_color = verdict_badge.get(
            v, ("⏳ En attente", "#9ca3af")
        )
        h = hyp_by_id.get(str(e.get("hypothesis_id")))
        theme = str((h or {}).get("theme") or e.get("theme") or "")
        created_date = str((h or {}).get("created_date") or e.get("created_date") or "")
        conf_orig = float((h or {}).get("confidence_score") or 0.0)
        delta = float(e.get("confidence_delta") or 0.0)
        conf_new = max(0.0, min(1.0, conf_orig + delta))

        confidence_label = str((h or {}).get("confidence_label") or "").strip()
        if not confidence_label:
            if conf_orig < 0.25:
                confidence_label = "Faible"
            elif conf_orig < 0.40:
                confidence_label = "Spéculatif"
            elif conf_orig < 0.55:
                confidence_label = "Modéré"
            elif conf_orig < 0.70:
                confidence_label = "Solide"
            elif conf_orig < 0.85:
                confidence_label = "Fort"
            else:
                confidence_label = "Très fort"

        market_verdict = str(e.get("market_verdict") or "")
        mb_text, mb_color = market_badge_map.get(
            market_verdict, ("🔒 Trop récente", "#3b82f6")
        )

        hyp_text = str(e.get("hypothesis_text", "") or "")

        st.markdown(
            f"""
            <div class="card-block">
              <div style="font-size:1rem;font-weight:600;color:#e5e7eb;margin-bottom:6px;">
                {hyp_text}
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:4px;font-size:0.78rem;">
                <span class="badge badge-theme">{theme}</span>
                <span class="badge" style="background:#111827;color:#e5e7eb;">Confiance : {confidence_label}</span>
                <span style="color:#9ca3af;">Créée le {created_date[:10]}</span>
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:6px;font-size:0.78rem;margin-bottom:4px;">
                <span class="badge" style="background:{vb_color}33;color:{vb_color};">{vb_text}</span>
                <span class="badge" style="background:{mb_color}33;color:{mb_color};">{mb_text}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Pourquoi ce verdict ?"):
            # Section A — Analyse textuelle
            reviews_used = e.get("reviews_used") or []
            if isinstance(reviews_used, list) and reviews_used:
                st.markdown(
                    f"_Analyse textuelle — basée sur les revues {reviews_used[0]} à {reviews_used[-1]}_"
                )
            else:
                st.markdown("_Analyse textuelle — plage de revues non précisée_")

            ev_for = e.get("evidence_for") or []
            ev_against = e.get("evidence_against") or []
            if ev_for:
                st.markdown("**Preuves pour :**")
                for item in ev_for:
                    st.markdown(f"- ✅ {item}")
            if ev_against:
                st.markdown("**Preuves contre :**")
                for item in ev_against:
                    st.markdown(f"- ❌ {item}")

            reasoning = str(e.get("reasoning") or "").strip()
            if reasoning:
                st.markdown(
                    f"<div style='color:#9ca3af;font-size:0.85rem;font-style:italic;margin-top:6px;'>{reasoning}</div>",
                    unsafe_allow_html=True,
                )

            # Section B — Validation marché (si disponible)
            if market_verdict:
                st.markdown("---")
                st.markdown("**Validation marché**")
                market_details = e.get("market_details") or []
                if isinstance(market_details, list) and market_details:
                    for md in market_details:
                        ticker = str(md.get("ticker") or "").upper()
                        perf = float(md.get("performance_3m") or 0.0)
                        color = "#16a34a" if perf >= 0 else "#ef4444"
                        st.markdown(
                            f"- `{ticker}` : "
                            f"<span style='color:{color};font-weight:600;'>{perf:+.1f}%</span>",
                            unsafe_allow_html=True,
                        )

            # Section C — Confiance δ
            st.markdown("---")
            arrow = "↗️" if delta > 0 else "↘️" if delta < 0 else "➡️"
            st.markdown(
                f"**Confiance δ** — Score initial : {conf_orig:.2f} → "
                f"Score actuel : {conf_new:.2f} ({arrow} {delta:+.2f} après back-testing)"
            )


# ---------------------------------------------------------------------------
# TAB 5 — Rapports
# ---------------------------------------------------------------------------

def tab_reports() -> None:
    if not REPORTS_DIR.exists():
        empty_state()
        return
    report_files = sorted(REPORTS_DIR.glob("*.md"), key=lambda p: extract_review_number(p.name), reverse=True)
    if not report_files:
        empty_state()
        return

    col_list, col_content = st.columns([3, 7])
    with col_list:
        st.markdown("**Rapports**")
        names = [p.name for p in report_files]
        labels = [p.stem for p in report_files]
        idx = st.radio("Rapport", range(len(names)), format_func=lambda i: labels[i], label_visibility="collapsed", key="report_sel")
        selected_name = names[idx]
    with col_content:
        selected_path = REPORTS_DIR / selected_name
        content = selected_path.read_text(encoding="utf-8")
        st.download_button("Télécharger le rapport (.md)", data=content, file_name=selected_name, mime="text/markdown")
        st.markdown(content)


def tab_polymarket() -> None:
    data = load_polymarket_analysis()
    spe_results = (data or {}).get("spe_results") or []
    summary = (data or {}).get("summary_stats") or {}
    last_updated = (data or {}).get("last_updated") or "—"
    markets_fetched = int((data or {}).get("markets_fetched") or 0)
    markets_analyzed = int((data or {}).get("markets_analyzed") or len(spe_results))

    st.markdown(
        """
        <div style="display:flex;justify-content:space-between;align-items:flex-end;margin-bottom:16px;">
          <div>
            <div style="font-size:24px;font-weight:650;color:#f4f4f5;margin-bottom:4px;">
              Opportunités Polymarket
            </div>
            <div style="font-size:13px;color:#a1a1aa;">
              Marchés sélectionnés et analysés par l'outil
            </div>
            </div>
          <div style="text-align:right;">
            <div style="font-size:12px;color:#9ca3af;margin-bottom:4px;">
              Dernière analyse : <span style="color:#e5e7eb;">{last_updated}</span>
            </div>
          </div>
        </div>
        """.format(
            last_updated=last_updated
        ),
        unsafe_allow_html=True,
    )

    col_sync, _ = st.columns([1, 3])
    with col_sync:
        if st.button("🔄 Synchroniser", type="primary"):
            import os as _os

            with st.spinner("Lancement de python main.py --polymarket ..."):
                _ = _os.system("python main.py --polymarket")
            st.rerun()

    if not spe_results:
        st.markdown(
            """
            <div class="empty-state">
              <p>Aucune donnée Polymarket disponible.</p>
              <p>Lancez : <code>python main.py --polymarket</code></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Lancer l'analyse", type="primary"):
            import os as _os

            with st.spinner("Lancement de python main.py --polymarket ..."):
                _ = _os.system("python main.py --polymarket")
            st.rerun()
        return

    # METRICS ROW — Tier A, Tier B, SPE moyen, Couverture moyenne, Marchés analysés
    tier_a = int(summary.get("tier_a") or 0)
    tier_b = int(summary.get("tier_b") or 0)
    avg_spe = (
        sum(float(r.get("spe") or 0.0) for r in spe_results) / len(spe_results)
        if spe_results
        else 0.0
    )
    avg_cov = float(summary.get("avg_coverage") or 0.0)

    m1, m2, m3, m4, m5 = st.columns(5)
    metrics = [
        (m1, "Tier A", str(tier_a)),
        (m2, "Tier B", str(tier_b)),
        (m3, "SPE moyen", f"{avg_spe*100:.0f}%"),
        (m4, "Couverture moyenne", f"{avg_cov*100:.0f}%"),
        (m5, "Marchés analysés", str(markets_analyzed)),
    ]
    for col, label, value in metrics:
        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{value}</div>'
                f'<div class="metric-label">{label}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    # FILTER ROW
    col_tier, col_pos, col_theme, col_sort = st.columns([1.2, 1.6, 2.5, 1.7])
    with col_tier:
        tier_filter = st.radio("Tier", ["Tous", "A", "B", "C"], horizontal=True, label_visibility="collapsed")
    with col_pos:
        position_filter = st.radio(
            "Position",
            ["Tous", "OUI", "NON", "SKIP"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with col_theme:
        themes = sorted({str(r.get("detected_theme") or "") for r in spe_results})
        theme_filter = st.multiselect(
            "Thème(s)",
            themes,
            default=themes,
            label_visibility="collapsed",
        )
    with col_sort:
        sort_mode = st.selectbox(
            "Tri",
            ["Meilleure opportunité", "Volume", "Divergence", "Confiance"],
            label_visibility="collapsed",
        )

    filtered: list[dict[str, Any]] = []
    for r in spe_results:
        tier = str(r.get("opportunity_tier") or "").upper()
        if tier_filter != "Tous" and tier != tier_filter:
            continue
        rec = str(r.get("recommended_position") or "SKIP").upper()
        if position_filter != "Tous" and rec != position_filter:
            continue
        theme = str(r.get("detected_theme") or "")
        if theme_filter and theme not in theme_filter:
            continue
        filtered.append(r)

    if sort_mode == "Volume":
        filtered.sort(
            key=lambda r: float(r.get("market_probability") or 0.0),
            reverse=True,
        )
    elif sort_mode == "Divergence":
        filtered.sort(key=lambda r: float(r.get("divergence_score") or 0.0), reverse=True)
    elif sort_mode == "Confiance":
        filtered.sort(
            key=lambda r: float(r.get("coverage_score") or 0.0), reverse=True
        )
    else:
        filtered.sort(
            key=lambda r: (
                {"A": 0, "B": 1, "C": 2, "D": 3}.get(
                    str(r.get("opportunity_tier") or "D").upper(), 3
                ),
                -float(r.get("divergence_score") or 0.0),
            )
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # OPPORTUNITY CARDS
    show_tier_d = st.checkbox("Afficher les marchés alignés (Tier D)", value=False)

    for r in filtered:
        tier = str(r.get("opportunity_tier") or "").upper()
        question = str(r.get("market_question") or "")
        end_date = ""  # la date est souvent incluse dans la question
        volume = 0.0

        spe = float(r.get("spe") or 0.0) * 100
        market_prob = float(r.get("market_probability") or 0.0) * 100
        score = float(r.get("divergence_score") or 0.0) * 100
        coverage_score = float(r.get("coverage_score") or 0.0)
        rec = str(r.get("recommended_position") or "SKIP").upper()
        key_facts = r.get("key_facts_used") or []
        key_uncertainty = str(r.get("key_uncertainty") or "")
        resolution_signal = str(r.get("resolution_signal") or "")

        url = (
            f"https://polymarket.com/event/{r.get('market_id')}"
            if r.get("market_id")
            else "https://polymarket.com"
        )

        if tier == "A":
            border_color = "#ffd60a"
            badge_bg = "#ffd60a22"
            badge_color = "#ffd60a"
            tier_label = "TIER A"
        elif tier == "B":
            border_color = "#0a84ff"
            badge_bg = "#0a84ff22"
            badge_color = "#0a84ff"
            tier_label = "TIER B"
        elif tier == "C":
            border_color = "#ff9f0a"
            badge_bg = "#ff9f0a22"
            badge_color = "#ff9f0a"
            tier_label = "TIER C"
        else:
            border_color = "#3a3a3c"
            badge_bg = "#3a3a3c22"
            badge_color = "#a1a1aa"
            tier_label = "TIER D"

        if rec == "YES":
            rec_label = "PRENDRE POSITION: OUI ✓"
            rec_bg = "#16a34a"
        elif rec == "NO":
            rec_label = "PRENDRE POSITION: NON ✕"
            rec_bg = "#dc2626"
        else:
            rec_label = "NE PAS PRENDRE POSITION"
            rec_bg = "#4b5563"

        # Couleur de SPE selon la couverture
        if coverage_score > 0.7:
            spe_color = "#f9fafb"
            coverage_bar = "█████"
            coverage_color = "#e5e5e5"
            coverage_note = "(fiabilité élevée)"
        elif coverage_score > 0.4:
            spe_color = "#fed7aa"
            coverage_bar = "████░"
            coverage_color = "#f97316"
            coverage_note = "(fiabilité modérée)"
        else:
            spe_color = "#d4d4d8"
            coverage_bar = "██░░░"
            coverage_color = "#9ca3af"
            coverage_note = "⚠️ fiabilité faible"

        bullets_html = ""
        for item in key_facts[:3]:
            if isinstance(item, dict):
                fact_text = str(item.get("fact") or "")
                source = str(item.get("source") or "")
                impact = str(item.get("impact") or "increases_probability")
            else:
                fact_text = str(item)
                source = ""
                impact = "increases_probability"

            if impact == "decreases_probability":
                arrow = "↓"
                fact_color = "#f97373"
            else:
                arrow = "↑"
                fact_color = "#4ade80"

            source_part = f" (Source: {source})" if source else ""
            bullets_html += (
                f"<li style='margin-bottom:4px;color:{fact_color};'>"
                f"{arrow} {fact_text}{source_part}"
                f"</li>"
            )

        base_style = (
            "background:#1a1d27;border-radius:14px;"
            f"border-left:4px solid {border_color};padding:18px 18px 14px 18px;"
            f"margin-bottom:16px;border:1px solid #2d323e;"
        )
        if tier == "D":
            base_style += "opacity:0.55;"
            if not show_tier_d:
                continue

        card_html = f"""
        <div style="{base_style}">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
            <div>
              <span style="display:inline-block;padding:4px 10px;border-radius:999px;background:{badge_bg};color:{badge_color};font-size:11px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;">
                {tier_label}
              </span>
            </div>
            <div>
              <span style="display:inline-block;padding:4px 10px;border-radius:999px;background:{rec_bg};color:#f9fafb;font-size:11px;font-weight:700;letter-spacing:0.05em;text-transform:uppercase;">
                {rec_label}
              </span>
            </div>
          </div>
          <div style="font-size:18px;font-weight:650;color:#f9fafb;margin-bottom:6px;">
            {question}
          </div>
          <div style="font-size:13px;color:#a1a1aa;margin-bottom:8px;">
            Clôture : {end_date} • Volume : ${volume:,.0f}
          </div>
          <div style="display:flex;gap:16px;margin-bottom:10px;">
            <div style="flex:1;">
              <div style="font-size:11px;color:#9ca3af;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:3px;">SPE</div>
              <div style="font-size:20px;font-weight:600;color:{spe_color};margin-bottom:4px;">{spe:.1f}%</div>
              <div style="width:100%;height:7px;border-radius:999px;background:#111827;overflow:hidden;">
                <div style="width:{min(max(spe,0),100):.1f}%;height:100%;background:linear-gradient(90deg,#22c55e,#a3e635);"></div>
              </div>
            </div>
            <div style="flex:1;">
              <div style="font-size:11px;color:#9ca3af;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:3px;">Polymarket</div>
              <div style="font-size:20px;font-weight:600;color:#e5e5e5;margin-bottom:4px;">{market_prob:.1f}%</div>
              <div style="width:100%;height:7px;border-radius:999px;background:#111827;overflow:hidden;">
                <div style="width:{min(max(market_prob,0),100):.1f}%;height:100%;background:linear-gradient(90deg,#3b82f6,#38bdf8);"></div>
              </div>
            </div>
          </div>
          <div style="font-size:13px;color:#e5e5e5;margin-bottom:8px;">
            <strong>Écart : {score:.1f} pts</strong>
          </div>
          <div style="font-size:13px;color:{coverage_color};margin-bottom:10px;">
            Couverture : {coverage_bar} {coverage_score*100:.0f}% <span style="font-size:11px;color:#9ca3af;">{coverage_note}</span><br/>
            <span style="font-size:11px;color:#9ca3af;">(fiabilité de notre estimation)</span>
          </div>
        </div>
        """

        st.markdown(card_html, unsafe_allow_html=True)

        with st.expander("▼ Analyse détaillée"):
            # Détails de couverture
            cov = r.get("coverage_detail") or {}
            rel_subj = int(cov.get("relevant_subjects_found") or 0)
            total_facts = int(cov.get("total_facts_used") or 0)
            reviews_topic = int(cov.get("reviews_covering_topic") or 0)
            most_recent = int(cov.get("most_recent_review") or 0)
            pdf_facts = int(cov.get("pdf_facts") or 0)
            web_facts = int(cov.get("web_facts") or 0)
            cov_before = cov.get("coverage_before_web")
            cov_after = cov.get("coverage_after_web")

            st.markdown(
                f"""
                <div style="font-size:13px;color:#e5e5e5;margin-bottom:6px;font-weight:600;">Données utilisées :</div>
                <ul style="margin:0 0 10px 18px;padding:0;font-size:13px;color:#d4d4d8;list-style:disc;">
                  <li>{rel_subj} sujet(s) pertinent(s) trouvés</li>
                  <li>{total_facts} fait(s) analysé(s)</li>"""
                + (
                    f"<li>{pdf_facts} faits PDF + {web_facts} faits web</li>"
                    if (pdf_facts or web_facts)
                    else ""
                )
                + f"""
                  <li>{reviews_topic} revue(s) couvrant ce sujet</li>
                  <li>Revue la plus récente : n°{most_recent}</li>
                </ul>
                """,
                unsafe_allow_html=True,
            )

            # Indicateur de tendance de couverture avant/après web
            if isinstance(cov_before, (int, float)) and isinstance(
                cov_after, (int, float)
            ):
                delta = float(cov_after) - float(cov_before)
                st.markdown(
                    f"""
                    <div style="font-size:12px;color:#9ca3af;margin-bottom:8px;">
                      Coverage avant ingestion web : {cov_before:.0%}<br>
                      Coverage après ingestion web  : {cov_after:.0%}<br>
                      Gain : <span style="color:{'#22c55e' if delta >= 0 else '#ef4444'};">{delta:+.0%}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                f"""
                <div style="font-size:13px;color:#e5e5e5;margin-bottom:6px;font-weight:600;">SPE — notre lecture des faits :</div>
                <div style="font-size:13px;color:#d4d4d8;margin-bottom:10px;line-height:1.5;">
                  {r.get("spe_rationale") or ""}
                </div>
                <div style="font-size:13px;color:#e5e5e5;margin-bottom:6px;font-weight:600;">Faits clés utilisés :</div>
                <ul style="margin:0 0 8px 18px;padding:0;font-size:13px;color:#d4d4d8;list-style:disc;">
                  {bullets_html}
                </ul>
                <div style="font-size:13px;color:#f97316;margin-top:4px;margin-bottom:6px;">
                  <strong>⚠️ Incertitude principale :</strong> {key_uncertainty}
                </div>
                <div style="font-size:13px;color:#e5e5e5;margin-top:4px;margin-bottom:6px;">
                  <strong>🔔 Signal de résolution :</strong> {resolution_signal}
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div style="font-size:12px;color:#9ca3af;margin-top:6px;display:flex;justify-content:space-between;align-items:center;">
                  <span>Volume : ${volume:,.0f} &nbsp;•&nbsp; Clôture : {end_date}</span>
                  <a href="{url}" target="_blank" style="color:#60a5fa;text-decoration:none;">
                    🔗 Voir sur Polymarket →
                  </a>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # BOTTOM SECTION — historique des alertes envoyées
    from modules.alert_manager import AlertManager

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Historique des alertes envoyées")
    alerts = AlertManager().load_sent_alerts()
    if not alerts:
        st.markdown(
            '<div class="empty-state">Aucune alerte envoyée pour l\'instant.</div>',
            unsafe_allow_html=True,
        )
    else:
        last_10 = alerts[-10:]
        for a in reversed(last_10):
            ts = str(a.get("timestamp") or "")
            tier = str(a.get("opportunity_tier") or "")
            subj = str(a.get("subject_name") or "")
            email_to = str(a.get("email_to") or "")
            st.markdown(
                f"- {ts} — Tier {tier} — {subj} — {email_to}",
            )

    # SETTINGS EXPANDER (affichage informatif ; la persistance reste à implémenter si besoin)
    with st.expander("⚙️ Configuration"):
        st.text_input("Email de destination", value=os.getenv("ALERT_EMAIL_TO", ""))
        st.slider(
            "Seuil de divergence (ALERT_THRESHOLD)",
            0.20,
            0.50,
            float(os.getenv("ALERT_THRESHOLD", "0.35")),
            0.01,
        )
        st.slider(
            "Volume minimum (ALERT_MIN_VOLUME)",
            1000,
            100000,
            int(float(os.getenv("ALERT_MIN_VOLUME", "5000"))),
            1000,
        )
        st.checkbox("Alertes actives", value=True)
        if st.button("Envoyer un email de test"):
            import os as _os

            with st.spinner("Envoi d'un email de test..."):
                _ = _os.system("python main.py --alert-test")
        st.markdown(
            """
            <div style="font-size:12px;color:#a1a1aa;margin-top:8px;">
              💡 Pour Gmail : Compte Google → Sécurité → Mots de passe des applications.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    set_page()
    inject_css()

    tab_labels = [
        "📡 Vue générale",
        "📈 Tendances",
        "💡 Investissements",
        "🎯 Back-testing",
        "📄 Rapports",
        "🔮 Polymarket",
    ]
    t1, t2, t3, t4, t5, t6 = st.tabs(tab_labels)
    with t1:
        tab_overview()
    with t2:
        tab_trends()
    with t3:
        tab_investments()
    with t4:
        tab_backtest()
    with t5:
        tab_reports()
    with t6:
        tab_polymarket()


if __name__ == "__main__":
    main()
