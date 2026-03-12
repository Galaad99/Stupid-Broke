from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI

from config import MODEL, OPENAI_API_KEY


class ReportGenerator:
    def __init__(self, base_data_dir: str | Path | None = None) -> None:
        if not OPENAI_API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY non défini dans l'environnement ou le fichier .env."
            )
        self.client = OpenAI(api_key=OPENAI_API_KEY)

        if base_data_dir is None:
            self.base_data_dir = Path(__file__).resolve().parents[1] / "data"
        else:
            self.base_data_dir = Path(base_data_dir)

        self.reports_dir = self.base_data_dir / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        prompts_dir = Path(__file__).resolve().parents[1] / "prompts"
        self.summary_prompt_path = prompts_dir / "report_synthesis.txt"

    # ------------------------------------------------------------------
    # Executive summary via GPT-4o
    # ------------------------------------------------------------------
    def _generate_executive_summary(
        self,
        filename: str,
        thematic_analysis: Dict[str, Any],
        temporal_comparison: Dict[str, Any],
        hypotheses: List[Dict[str, Any]],
    ) -> str:
        """
        Demande à GPT-4o de produire un résumé exécutif en 3 paragraphes.
        """
        prompt = self.summary_prompt_path.read_text(encoding="utf-8").strip()

        # Contexte compact pour le modèle
        context = {
            "filename": filename,
            "themes": thematic_analysis,
            "temporal_comparison": temporal_comparison,
            "hypotheses": [
                {
                    "theme": h.get("theme"),
                    "hypothesis": h.get("hypothesis"),
                    "confidence_score": h.get("confidence_score"),
                    "status": h.get("status", ""),
                }
                for h in hypotheses
            ],
        }

        user_content = (
            "Voici l'analyse structurée et le contexte pour cette revue. "
            "Utilise ces informations pour rédiger le résumé exécutif demandé.\n\n"
            f"{context}"
        )

        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.4,
        )

        text = response.choices[0].message.content or ""
        return text.strip()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def generate_report(
        self,
        filename: str,
        thematic_analysis: Dict[str, Any],
        temporal_comparison: Dict[str, Any],
        hypotheses: List[Dict[str, Any]],
        all_hypotheses_history: List[Dict[str, Any]],
    ) -> str:
        """
        Génère un rapport Markdown complet et le sauvegarde.

        Retourne le chemin du fichier généré.
        """
        exec_summary = self._generate_executive_summary(
            filename, thematic_analysis, temporal_comparison, hypotheses
        )

        today_str = datetime.utcnow().date().isoformat()

        lines: List[str] = []
        # Titre
        lines.append(f"# Rapport d'analyse — {filename}")
        lines.append(f"*Généré le {today_str}*")
        lines.append("")

        # Résumé exécutif
        lines.append("## Résumé exécutif")
        lines.append("")
        lines.append(exec_summary)
        lines.append("")

        # 1. Synthèse thématique
        lines.append("## 1. Synthèse thématique")
        lines.append("")
        for theme, content in (thematic_analysis or {}).items():
            summary = (content.get("summary") or "").strip()
            key_facts = content.get("key_facts") or []
            actors = content.get("actors") or []
            signals = content.get("signals") or []

            lines.append(f"### {theme}")
            lines.append("")
            if summary:
                lines.append(summary)
                lines.append("")

            if key_facts:
                lines.append("**Faits clés :**")
                for fact in key_facts:
                    lines.append(f"- {fact}")
                lines.append("")

            if actors:
                lines.append("**Acteurs :** " + ", ".join(actors))
            if signals:
                lines.append("**Signaux :** " + ", ".join(signals))
            lines.append("")

        # 2. Évolution par rapport aux revues précédentes
        lines.append("## 2. Évolution par rapport aux revues précédentes")
        lines.append("")
        first_review = bool(temporal_comparison.get("first_review"))
        if first_review:
            lines.append(
                "Première revue analysée — pas de comparaison disponible."
            )
            lines.append("")
        else:
            intensifying = temporal_comparison.get("intensifying_themes") or []
            stable = temporal_comparison.get("stable_themes") or []
            declining = temporal_comparison.get("declining_themes") or []
            new_actors = temporal_comparison.get("new_actors") or []
            recurring = temporal_comparison.get("recurring_signals") or []
            shifts = temporal_comparison.get("narrative_shifts") or []

            if intensifying:
                lines.append("**Thèmes en intensification :** " + ", ".join(intensifying))
            if stable:
                lines.append("**Thèmes stables :** " + ", ".join(stable))
            if declining:
                lines.append("**Thèmes en retrait :** " + ", ".join(declining))
            if new_actors:
                lines.append("**Nouveaux acteurs :** " + ", ".join(new_actors))
            if recurring:
                lines.append(
                    "**Signaux récurrents :** " + ", ".join(recurring)
                )
            if shifts:
                lines.append(
                    "**Évolutions de la narration :** " + ", ".join(shifts)
                )
            lines.append("")

        # 3. Hypothèses d'investissement
        lines.append("## 3. Hypothèses d'investissement")
        lines.append("")
        if not hypotheses:
            lines.append("Aucune hypothèse d'investissement n'a été générée.")
            lines.append("")
        else:
            for hyp in hypotheses:
                title = str(hyp.get("hypothesis", "")).strip() or "(Hypothèse sans titre)"
                theme = str(hyp.get("theme", ""))
                logic_chain = hyp.get("logic_chain") or []
                sectors = hyp.get("related_sectors") or []
                assets = hyp.get("related_assets") or []
                conf = float(hyp.get("confidence_score", 0.0) or 0.0)
                conf_rat = str(hyp.get("confidence_rationale", "")).strip()
                counter = hyp.get("counter_signals") or []

                lines.append(f"### {title}")
                lines.append("")
                lines.append(f"**Thème :** {theme}")
                if logic_chain:
                    lines.append("**Raisonnement :**")
                    for idx, step in enumerate(logic_chain, start=1):
                        lines.append(f"{idx}. {step}")
                if sectors:
                    lines.append(
                        "**Secteurs concernés :** " + ", ".join(map(str, sectors))
                    )
                if assets:
                    lines.append(
                        "**Actifs liés :** " + ", ".join(map(str, assets))
                    )

                lines.append(
                    f"**Confiance :** {conf:.2f}/1.0 — {conf_rat}"
                )

                if counter:
                    lines.append(
                        "**Risques et contre-arguments :** "
                        + "; ".join(map(str, counter))
                    )
                lines.append("")

        # 4. Suivi des hypothèses actives
        lines.append("## 4. Suivi des hypothèses actives")
        lines.append("")
        active = [
            h
            for h in all_hypotheses_history
            if str(h.get("status", "")).lower() in {"active", "weakened"}
        ]

        if not active:
            lines.append("Aucune hypothèse active à ce jour.")
            lines.append("")
        else:
            lines.append(
                "| ID | Thème | Hypothèse | Confiance | Statut | Dernière mise à jour |"
            )
            lines.append(
                "| --- | --- | --- | --- | --- | --- |"
            )
            for h in active:
                hid = str(h.get("id", ""))
                theme = str(h.get("theme", ""))
                hyp_txt = str(h.get("hypothesis", ""))[:80].replace("\n", " ")
                conf = float(h.get("confidence_score", 0.0) or 0.0)
                status = str(h.get("status", ""))
                last = str(h.get("last_updated", "")) or str(
                    h.get("created_date", "")
                )

                lines.append(
                    f"| {hid} | {theme} | {hyp_txt} | {conf:.2f} | {status} | {last} |"
                )
            lines.append("")

        report_content = "\n".join(lines)
        return self.save_report(report_content, filename)

    def save_report(self, report_content: str, filename: str) -> str:
        """
        Sauvegarde le rapport dans data/reports/{filename}_report.md
        et renvoie le chemin absolu.
        """
        stem = Path(filename).stem
        path = self.reports_dir / f"{stem}_report.md"
        path.write_text(report_content, encoding="utf-8")
        return str(path)

