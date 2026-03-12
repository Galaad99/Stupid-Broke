from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import plotly.express as px
import streamlit as st


DATA_DIR = Path("data")
KB_DIR = DATA_DIR / "knowledge_base"
REPORTS_DIR = DATA_DIR / "reports"


def set_page() -> None:
    st.set_page_config(
        page_title="Newsflow Analyst Dashboard",
        layout="wide",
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


def load_hypotheses() -> List[Dict[str, Any]]:
    hypos_path = KB_DIR / "hypotheses.json"
    hypos = load_json_list(hypos_path)
    return hypos


def empty_state() -> None:
    st.warning(
        "Aucune revue analysée pour l'instant.\n\n"
        "Lancez : `python main.py --pdf data/pdfs/votre_revue.pdf`"
    )


# ---------------------------------------------------------------------------
# PAGE 1 — Vue générale
# ---------------------------------------------------------------------------
def page_overview() -> None:
    st.title("📊 Vue générale")
    st.caption(
        "Synthèse globale des revues analysées et de l’activité des hypothèses."
    )

    reviews = load_reviews()
    hypos = load_hypotheses()

    if not reviews:
        empty_state()
        return

    total_reviews = len(reviews)
    active_hypos = [
        h
        for h in hypos
        if str(h.get("status", "")).lower() in {"active", "weakened"}
    ]
    total_active_hypos = len(active_hypos)

    most_recent = max(reviews, key=lambda r: int(r.get("review_number") or 0))
    most_recent_date = most_recent.get("review_date") or "N/A"

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Nombre de revues analysées", total_reviews)
    with col2:
        st.metric("Hypothèses actives", total_active_hypos)
    with col3:
        st.metric("Dernière revue", most_recent_date)

    # Bar chart: nombre de faits clés par thème (toutes revues)
    theme_fact_counts: Dict[str, int] = {}
    for review in reviews:
        themes = review.get("themes") or {}
        if not isinstance(themes, dict):
            continue
        for theme_name, content in themes.items():
            key_facts = content.get("key_facts") or []
            if not isinstance(key_facts, list):
                continue
            theme_fact_counts[theme_name] = theme_fact_counts.get(theme_name, 0) + len(
                key_facts
            )

    if theme_fact_counts:
        st.subheader("Faits clés par thème (toutes revues)")
        bar_fig = px.bar(
            x=list(theme_fact_counts.keys()),
            y=list(theme_fact_counts.values()),
            labels={"x": "Thème", "y": "Nombre de faits clés"},
        )
        st.plotly_chart(bar_fig, use_container_width=True)

    # Line chart: nombre de thèmes par revue
    review_numbers: List[int] = []
    theme_counts: List[int] = []
    for review in reviews:
        rn = int(review.get("review_number") or 0)
        themes = review.get("themes") or {}
        count = len(themes) if isinstance(themes, dict) else 0
        review_numbers.append(rn)
        theme_counts.append(count)

    if review_numbers:
        st.subheader("Nombre de thèmes identifiés par revue")
        line_fig = px.line(
            x=review_numbers,
            y=theme_counts,
            labels={"x": "Numéro de revue", "y": "Nombre de thèmes"},
        )
        st.plotly_chart(line_fig, use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE 2 — Tendances par thème
# ---------------------------------------------------------------------------
THEMES = [
    "Geopolitics",
    "Economics",
    "Energy & Commodities",
    "Technology",
    "Military & Defense",
    "Financial Markets",
    "Industrial Transformation",
]


def page_theme_trends() -> None:
    st.title("📈 Tendances par thème")
    st.caption(
        "Évolution d’un thème à travers les différentes revues et acteurs dominants."
    )

    reviews = load_reviews()
    if not reviews:
        empty_state()
        return

    theme = st.selectbox("Sélectionnez un thème", THEMES, index=0)

    # Construire la timeline pour ce thème
    timeline: List[Dict[str, Any]] = []
    actor_freq: Dict[str, int] = {}

    for review in reviews:
        themes = review.get("themes") or {}
        if not isinstance(themes, dict) or theme not in themes:
            continue
        theme_data = themes.get(theme, {}) or {}
        summary = str(theme_data.get("summary", "") or "")
        summary_excerpt = summary[:300].replace("\n", " ")
        key_facts = theme_data.get("key_facts") or []
        actors = theme_data.get("actors") or []

        rn = int(review.get("review_number") or 0)
        date = review.get("review_date") or ""

        timeline.append(
            {
                "review_number": rn,
                "review_date": date,
                "summary_excerpt": summary_excerpt,
                "key_facts_count": len(key_facts),
            }
        )

        for actor in actors:
            actor = str(actor).strip()
            if actor:
                actor_freq[actor] = actor_freq.get(actor, 0) + 1

    if not timeline:
        st.info("Ce thème n'apparaît dans aucune revue pour l'instant.")
        return

    # Afficher la timeline sous forme de cartes
    st.subheader(f"Timeline du thème : {theme}")
    for entry in sorted(timeline, key=lambda x: x["review_number"]):
        st.markdown(
            f"**Revue {entry['review_number']}** — {entry['review_date']}  \n"
            f"{entry['summary_excerpt']}  \n"
            f"**Faits clés :** {entry['key_facts_count']}"
        )
        st.markdown("---")

    # Line chart: key_facts_count over time
    st.subheader("Intensité du thème (nombre de faits clés par revue)")
    line_fig = px.line(
        x=[e["review_number"] for e in timeline],
        y=[e["key_facts_count"] for e in timeline],
        labels={"x": "Numéro de revue", "y": "Nombre de faits clés"},
    )
    st.plotly_chart(line_fig, use_container_width=True)

    # "Word cloud" simplifié des acteurs : tableau de fréquences
    st.subheader("Acteurs les plus fréquents pour ce thème")
    if actor_freq:
        freq_rows = [
            {"Acteur": actor, "Occurrences": count}
            for actor, count in sorted(
                actor_freq.items(), key=lambda x: x[1], reverse=True
            )
        ]
        st.dataframe(freq_rows, use_container_width=True)
    else:
        st.info("Aucun acteur n'a été identifié pour ce thème.")


# ---------------------------------------------------------------------------
# PAGE 3 — Hypothèses d’investissement
# ---------------------------------------------------------------------------
def render_confidence_bar(score: float) -> None:
    # Couleur selon le niveau de confiance
    if score < 0.4:
        color = "#e74c3c"  # rouge
    elif score < 0.7:
        color = "#e67e22"  # orange
    else:
        color = "#2ecc71"  # vert

    pct = max(0.0, min(1.0, float(score))) * 100
    bar_html = f"""
    <div style="background-color:#333333;border-radius:4px;width:100%;height:14px;">
      <div style="background-color:{color};width:{pct:.1f}%;height:14px;border-radius:4px;"></div>
    </div>
    <div style="font-size:0.8rem;margin-top:2px;">{score:.2f} / 1.0</div>
    """
    st.markdown(bar_html, unsafe_allow_html=True)


def page_hypotheses() -> None:
    st.title("💡 Hypothèses d'investissement")
    st.caption(
        "Vue consolidée des hypothèses d’investissement, de leur confiance et de leur statut."
    )

    hypos = load_hypotheses()
    if not hypos:
        empty_state()
        return

    # Filtres
    with st.sidebar:
        st.subheader("Filtres (hypothèses)")
        themes_available = sorted(
            {str(h.get("theme", "")) for h in hypos if h.get("theme")}
        )
        theme_filter = st.selectbox(
            "Filtrer par thème", ["(Tous)"] + themes_available, index=0
        )
        min_conf = st.slider(
            "Confiance minimale",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
        )

    # Appliquer filtres
    filtered = []
    for h in hypos:
        theme = str(h.get("theme", ""))
        score = float(h.get("confidence_score", 0.0) or 0.0)
        if theme_filter != "(Tous)" and theme != theme_filter:
            continue
        if score < min_conf:
            continue
        filtered.append(h)

    if not filtered:
        st.info("Aucune hypothèse ne correspond aux filtres sélectionnés.")
        return

    # Groupement par statut
    groups: Dict[str, List[Dict[str, Any]]] = {"active": [], "confirmed": [], "weakened": []}
    for h in filtered:
        status = str(h.get("status", "active")).lower()
        if status not in groups:
            groups[status] = []
        groups[status].append(h)

    for status, items in groups.items():
        if not items:
            continue
        st.subheader(status.capitalize())
        for h in items:
            with st.container():
                st.markdown(f"### {h.get('hypothesis', '')}")
                st.markdown(f"**Thème :** `{h.get('theme', '')}`")

                score = float(h.get("confidence_score", 0.0) or 0.0)
                st.markdown("**Confiance :**")
                render_confidence_bar(score)

                logic_chain = h.get("logic_chain") or []
                if logic_chain:
                    st.markdown("**Raisonnement :**")
                    for i, step in enumerate(logic_chain, start=1):
                        st.markdown(f"{i}. {step}")

                sectors = h.get("related_sectors") or []
                assets = h.get("related_assets") or []
                if sectors:
                    st.markdown(
                        "**Secteurs concernés :** "
                        + ", ".join(f"`{s}`" for s in sectors)
                    )
                if assets:
                    st.markdown(
                        "**Actifs liés :** "
                        + ", ".join(f"`{a}`" for a in assets)
                    )

                supporting = h.get("supporting_signals") or []
                counter = h.get("counter_signals") or []
                if supporting:
                    st.markdown("**Signaux de soutien :**")
                    for s in supporting:
                        st.markdown(f"- ✅ {s}")
                if counter:
                    st.markdown("**Signaux de contre-tendance / risques :**")
                    for s in counter:
                        st.markdown(f"- ❌ {s}")

                created = h.get("created_date", "")
                updated = h.get("last_updated", "")
                st.markdown(
                    f"*Créé le :* {created}  \n"
                    f"*Dernière mise à jour :* {updated}"
                )
                st.markdown("---")


# ---------------------------------------------------------------------------
# PAGE 4 — Rapports
# ---------------------------------------------------------------------------
def page_reports() -> None:
    st.title("📄 Rapports")
    st.caption("Consulter et télécharger les rapports Markdown générés.")

    if not REPORTS_DIR.exists():
        empty_state()
        return

    report_files = sorted(
        REPORTS_DIR.glob("*.md"),
        key=lambda p: extract_review_number(p.name),
    )

    if not report_files:
        empty_state()
        return

    names = [p.name for p in report_files]
    selected_name = st.selectbox("Sélectionnez un rapport", names)
    selected_path = REPORTS_DIR / selected_name

    content = selected_path.read_text(encoding="utf-8")
    st.markdown(content)

    st.download_button(
        label="Télécharger le rapport (.md)",
        data=content,
        file_name=selected_name,
        mime="text/markdown",
    )


def main() -> None:
    set_page()

    st.sidebar.title("Newsflow Analyst")
    page = st.sidebar.radio(
        "Navigation",
        [
            "📊 Vue générale",
            "📈 Tendances par thème",
            "💡 Hypothèses d'investissement",
            "📄 Rapports",
        ],
    )

    if page == "📊 Vue générale":
        page_overview()
    elif page == "📈 Tendances par thème":
        page_theme_trends()
    elif page == "💡 Hypothèses d'investissement":
        page_hypotheses()
    elif page == "📄 Rapports":
        page_reports()


if __name__ == "__main__":
    main()

