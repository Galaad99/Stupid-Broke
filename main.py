import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Set

import schedule
from rich.console import Console
from rich.table import Table

from modules.backtester import Backtester
from modules.pdf_extractor import PDFExtractor
from modules.thematic_analyzer import ThematicAnalyzer
from modules.knowledge_store import KnowledgeStore
from modules.temporal_comparator import TemporalComparator
from modules.investment_hypothesis import InvestmentHypothesisGenerator
from modules.theme_consolidator import ThemeConsolidator
from modules.report_generator import ReportGenerator
from modules.polymarket_connector import PolymarketConnector
from modules.alert_manager import AlertManager
from modules.web_ingester import WebIngester, get_last_web_ingestion_stats


console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Newsflow Analyst pipeline runner")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pdf", type=str, help="Chemin vers un PDF à analyser")
    group.add_argument(
        "--watch",
        action="store_true",
        help="Surveiller en continu le dossier data/pdfs/ pour de nouveaux PDFs",
    )
    group.add_argument(
        "--backtest",
        action="store_true",
        help="Lancer le backtest des hypothèses actives",
    )
    group.add_argument(
        "--hypo-only",
        type=str,
        help=(
            "Ne faire que la génération d'hypothèses à partir d'une analyse "
            "déjà existante (chemin vers le PDF déjà traité)."
        ),
    )
    group.add_argument(
        "--hypo-from-kb",
        action="store_true",
        help=(
            "Générer des hypothèses globales à partir de l'historique complet "
            "des revues (reviews_history.json), sans se limiter à un seul PDF."
        ),
    )
    group.add_argument(
        "--fix-date",
        type=str,
        help=(
            "Ne recalculer que la date de revue (review_date) pour un PDF déjà "
            "extrait/analysé, sans relancer tout le pipeline."
        ),
    )
    group.add_argument(
        "--polymarket",
        action="store_true",
        help="Analyser les divergences entre hypothèses et marchés Polymarket",
    )
    group.add_argument(
        "--alert-test",
        action="store_true",
        help="Envoyer un email de test avec une opportunité Polymarket fictive",
    )
    group.add_argument(
        "--ingest-web",
        action="store_true",
        help="Lancer l'ingestion quotidienne des articles web (Reuters, FT, Bloomberg)",
    )
    group.add_argument(
        "--watch-web",
        action="store_true",
        help="Planifier l'ingestion web quotidienne et rester en veille",
    )
    return parser.parse_args()


def run_pipeline_for_pdf(pdf_path: Path) -> None:
    """
    Exécute le pipeline complet pour un seul PDF.
    Gère les erreurs de bout en bout sans faire crasher le programme.
    """
    start_time = time.time()
    filename = pdf_path.name

    console.rule(f"[bold]Pipeline for {filename}[/bold]")

    extractor = PDFExtractor()
    analyzer = ThematicAnalyzer()
    store = KnowledgeStore()
    comparator = TemporalComparator()
    hypo_generator = InvestmentHypothesisGenerator()
    report_gen = ReportGenerator()

    # 1. PDFExtractor: load from cache if available, else Vision extraction
    try:
        cached = extractor.load_extracted(str(pdf_path))
        if cached is not None:
            text = cached.get("text", "")
            extracted_path = str(extractor._processed_path_for(str(pdf_path)))
            console.print(f"[yellow]⚡ Already extracted, loading from cache: {filename}[/yellow]")
        else:
            console.print(f"[blue]⟳ Extracting text from {filename}...[/blue]")
            text = extractor.extract_text(str(pdf_path))
            extracted_path = extractor.save_extracted(text, str(pdf_path))
            page_count = text.count("--- Page ")
            console.print(
                f"[green]✓ Extraction complete — {page_count} pages processed[/green]"
            )
        if not text:
            console.print(f"[red]Error: no text extracted for {filename}[/red]")
            return
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error during extraction: {exc}[/red]")
        return

    # 2. ThematicAnalyzer
    try:
        console.print("[blue]⟳ Analyzing themes...[/blue]")
        chunks = extractor.chunk_text(text)
        analysis = analyzer.analyze_themes(chunks, filename)
        analysis_path = analyzer.save_analysis(analysis, filename)
        n_themes = len(analysis)
        console.print(f"[green]✓ {n_themes} themes identified[/green]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error during thematic analysis: {exc}[/red]")
        return

    # 3. KnowledgeStore: load history & hypotheses
    try:
        history = store.get_all_reviews()
        all_hypotheses = store.get_hypotheses()
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error loading knowledge base: {exc}[/red]")
        history = []
        all_hypotheses = []

    # 3b. Backtest learning insights (if backtest results exist)
    backtest_insights = None
    backtest_path = store.kb_dir / "backtest_results.json"
    if backtest_path.is_file():
        try:
            backtest_data = json.loads(backtest_path.read_text(encoding="utf-8"))
            evaluations = backtest_data.get("evaluations") or []
            calibration_stats = {}
            cal_path = store.kb_dir / "calibration_stats.json"
            if cal_path.is_file():
                cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
                calibration_stats = cal_data.get("by_theme") or {}
            backtester = Backtester()
            backtest_insights = backtester.extract_learning_insights(
                evaluations, calibration_stats
            )
            console.print(
                "[yellow]⟳ Injecting lessons from past backtests...[/yellow]"
            )
        except Exception as exc:  # noqa: BLE001
            console.print(
                f"[red]Error loading backtest insights: {exc}[/red]"
            )

    # new review structure, aligned with *_analysis.json
    # On essaie d'abord de récupérer la review_date calculée lors de l'analyse,
    # qui correspond à la date de parution de la revue (et non à la date du jour).
    try:
        analysis_payload_path = analyzer._processed_analysis_path_for(  # type: ignore[attr-defined]
            filename
        )
        review_date: str = time.strftime("%Y-%m-%d")
        if analysis_payload_path.is_file():
            payload = json.loads(analysis_payload_path.read_text(encoding="utf-8"))
            review_date = str(payload.get("review_date") or review_date)
    except Exception:
        review_date = time.strftime("%Y-%m-%d")

    new_review = {
        "filename": filename,
        "review_date": review_date,
        "themes": analysis,
    }

    # 4. TemporalComparator
    try:
        console.print(
            f"[blue]⟳ Comparing with {len(history)} previous reviews...[/blue]"
        )
        temporal_view = comparator.compare_with_history(new_review, history)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error during temporal comparison: {exc}[/red]")
        temporal_view = {
            "first_review": len(history) == 0,
            "intensifying_themes": [],
            "stable_themes": [],
            "declining_themes": [],
            "new_actors": [],
            "recurring_signals": [],
            "narrative_shifts": [],
        }

    # 4b. Construire un contexte multi-revues par thème pour renforcer les hypothèses
    recent_by_theme: dict[str, list[dict[str, Any]]] = {}
    try:
        # On regarde, pour chaque thème du PDF courant, dans quelles revues passées
        # il apparaît, et on garde les 10 plus récentes avec quelques signaux.
        for theme in analysis.keys():
            themed_reviews: list[dict[str, Any]] = []
            for rev in history:
                if not isinstance(rev, dict):
                    continue
                themes_map = rev.get("themes") or {}
                if not isinstance(themes_map, dict) or theme not in themes_map:
                    continue
                t_content = themes_map.get(theme) or {}
                signals = t_content.get("signals") or []
                if not isinstance(signals, list):
                    signals = []
                themed_reviews.append(
                    {
                        "filename": rev.get("filename"),
                        "review_date": rev.get("review_date"),
                        "signals": signals[:10],
                    }
                )
            # On garde seulement les 10 revues les plus récentes pour ce thème
            if themed_reviews:
                recent_by_theme[theme] = themed_reviews[-10:]
        if recent_by_theme:
            temporal_view["recent_reviews_by_theme"] = recent_by_theme  # type: ignore[index]
    except Exception as exc:  # noqa: BLE001
        console.print(f"[yellow]Warning building multi-review context: {exc}[/yellow]")

    # 5. InvestmentHypothesisGenerator
    new_hypotheses = []
    updated_hypotheses = []
    try:
        console.print("[blue]⟳ Generating investment hypotheses...[/blue]")

        # Generate new hypotheses
        new_hypotheses = hypo_generator.generate_hypotheses(
            thematic_analysis=analysis,
            temporal_comparison=temporal_view,
            existing_hypotheses=all_hypotheses,
            backtest_insights=backtest_insights,
            source_review_filename=filename,
        )

        # Update existing active hypotheses
        for hyp in all_hypotheses:
            status = str(hyp.get("status", "active")).lower()
            if status not in {"active", "weakened"}:
                continue
            updated = hypo_generator.update_existing_hypothesis(
                hypothesis=hyp,
                new_analysis=new_review,
            )
            updated_hypotheses.append(updated)

        console.print(f"[green]✓ {len(new_hypotheses)} hypotheses generated[/green]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error during hypothesis generation: {exc}[/red]")

    # Fusion pour le reporting (anciennes + nouvelles + mises à jour)
    combined_hypotheses = all_hypotheses + new_hypotheses
    # Remplacer les anciennes versions par les mises à jour si même id
    by_id = {str(h.get("id")): h for h in combined_hypotheses if h.get("id")}
    for uh in updated_hypotheses:
        hid = str(uh.get("id"))
        if hid:
            by_id[hid] = uh
    combined_hypotheses = list(by_id.values())

    # 6. KnowledgeStore persistance
    try:
        added = store.add_review(new_review)
        if not added:
            console.print(f"[yellow]⚡ Review already in knowledge base: {filename}[/yellow]")
        for hyp in new_hypotheses:
            store.save_hypothesis(hyp)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error saving to knowledge store: {exc}[/red]")

    # 7. ReportGenerator
    try:
        report_path = report_gen.generate_report(
            filename=filename,
            thematic_analysis=analysis,
            temporal_comparison=temporal_view,
            hypotheses=combined_hypotheses,
            all_hypotheses_history=combined_hypotheses,
        )
        console.print(f"[green]✓ Report saved to {report_path}[/green]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error generating report: {exc}[/red]")
        report_path = None

    # 8. Final rich summary
    try:
        table = Table(title="Thematic Summary")
        table.add_column("Theme", style="bold")
        table.add_column("Key Facts", justify="right")
        table.add_column("Signals", justify="right")

        for theme, content in analysis.items():
            key_facts = content.get("key_facts") or []
            signals = content.get("signals") or []
            table.add_row(theme, str(len(key_facts)), str(len(signals)))

        console.print(table)

        console.print("\n[bold]Investment Hypotheses[/bold]")
        if not combined_hypotheses:
            console.print("No hypotheses available.")
        else:
            hypo_table = Table()
            hypo_table.add_column("Theme")
            hypo_table.add_column("Hypothesis")
            hypo_table.add_column("Confidence", justify="right")
            hypo_table.add_column("Status")

            for hyp in combined_hypotheses:
                conf = float(hyp.get("confidence_score", 0.0) or 0.0)
                hypo_table.add_row(
                    str(hyp.get("theme", "")),
                    str(hyp.get("hypothesis", ""))[:80] + "...",
                    f"{conf:.2f}",
                    str(hyp.get("status", "")),
                )

            console.print(hypo_table)

        if report_path:
            console.print(f"\n📄 Full report: {report_path}")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error printing summary: {exc}[/red]")

    elapsed = time.time() - start_time
    console.print(f"\n[dim]Total processing time: {elapsed:.2f} seconds[/dim]\n")


def watch_mode() -> None:
    """
    Surveille data/pdfs/ toutes les 30 secondes et traite les nouveaux PDFs.
    Ne traite que les PDFs qui n'ont pas déjà un fichier correspondant dans
    data/pdfs/processed/ (mode incrémental).
    """
    pdfs_dir = Path("data/pdfs")
    processed_dir = pdfs_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Charger la base de connaissances au démarrage
    store = KnowledgeStore()
    history = store.get_all_reviews()
    n_reviews = len(history)

    console.rule("[bold]Watch mode[/bold]")
    console.print(f"[green]✓ Knowledge base loaded: {n_reviews} reviews already analyzed[/green]")
    console.print(f"[blue]⟳ Watching for new PDFs in data/pdfs/...[/blue]")
    console.print(f"Watching folder: {pdfs_dir.resolve()} (Ctrl+C to stop)")

    seen: Set[Path] = set()

    # Traiter d'abord les PDFs déjà présents au démarrage qui ne sont pas
    # déjà dans processed/, dans l'ordre du numéro de revue.
    existing_pdfs = sorted(
        [
            p
            for p in pdfs_dir.glob("*.pdf")
            if p.name != "processed" and not (processed_dir / p.name).exists()
        ],
        key=lambda p: _extract_review_number_from_path(p),
    )

    for pdf in existing_pdfs:
        full = pdf.resolve()
        seen.add(full)
        console.print(f"[green]✓ New PDF detected: {pdf.name}[/green]")
        try:
            run_pipeline_for_pdf(full)
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]Unexpected error in pipeline: {exc}[/red]")

        # Déplacer le PDF traité dans processed/
        try:
            target = processed_dir / pdf.name
            pdf.rename(target)
        except Exception as exc:  # noqa: BLE001
            console.print(
                f"[red]Error moving processed PDF {pdf.name}: {exc}[/red]"
            )

    try:
        while True:
            for pdf in pdfs_dir.glob("*.pdf"):
                if pdf.name == "processed":
                    continue
                # Ne pas traiter un PDF déjà présent dans processed/
                if (processed_dir / pdf.name).exists():
                    continue
                full = pdf.resolve()
                if full in seen:
                    continue

                seen.add(full)
                console.print(f"[green]✓ New PDF detected: {pdf.name}[/green]")

                try:
                    run_pipeline_for_pdf(full)
                except Exception as exc:  # noqa: BLE001
                    console.print(f"[red]Unexpected error in pipeline: {exc}[/red]")

                # Déplacer le PDF traité dans processed/
                try:
                    target = processed_dir / pdf.name
                    pdf.rename(target)
                except Exception as exc:  # noqa: BLE001
                    console.print(
                        f"[red]Error moving processed PDF {pdf.name}: {exc}[/red]"
                    )

            time.sleep(30)
    except KeyboardInterrupt:
        console.print("\n[dim]Watch mode interrupted by user.[/dim]")


def run_fix_date_only(pdf_path: Path) -> None:
    """
    Ne recalculer que la review_date pour un PDF déjà extrait/analysé.

    - On utilise la nouvelle logique robuste de ThematicAnalyzer._infer_review_date
      (vision sur la couverture + parsing texte).
    - On met à jour :
        * data/processed/<stem>_analysis.json (champ review_date)
        * data/knowledge_base/reviews_history.json (entrée correspondante)
    - Aucune ré‑extraction, analyse thématique ou génération d'hypothèses.
    """
    start_time = time.time()
    filename = pdf_path.name

    console.rule(f"[bold]Fix review_date only for {filename}[/bold]")

    analyzer = ThematicAnalyzer()
    store = KnowledgeStore()

    try:
        analysis_path = analyzer._processed_analysis_path_for(filename)  # type: ignore[attr-defined]
        if not analysis_path.is_file():
            console.print(
                f"[red]No existing thematic analysis found for {filename} "
                f"({analysis_path}). Run --pdf first.[/red]"
            )
            return
        payload = json.loads(analysis_path.read_text(encoding="utf-8"))
        themes = payload.get("themes") or {}
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error loading existing analysis: {exc}[/red]")
        return

    # 1. Recalculer une date de revue robuste
    try:
        new_review_date = analyzer._infer_review_date(filename)  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error inferring review_date: {exc}[/red]")
        return

    console.print(f"[green]✓ New review_date for {filename}: {new_review_date}[/green]")

    # 2. Mettre à jour le fichier *_analysis.json
    try:
        payload["review_date"] = new_review_date
        analysis_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        console.print(f"[green]✓ Updated analysis file: {analysis_path}[/green]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error updating analysis file: {exc}[/red]")
        return

    # 3. Mettre à jour / insérer l'entrée correspondante dans reviews_history.json
    try:
        review_record: Dict[str, Any] = {
            "filename": filename,
            "review_date": new_review_date,
            "themes": themes,
        }
        # add_review fait un upsert basé sur filename depuis notre dernière
        # modification (mise à jour en place si l'entrée existe déjà).
        added = store.add_review(review_record)
        if added:
            console.print(
                "[yellow]⚡ Entry did not exist in reviews_history; created it.[/yellow]"
            )
        else:
            console.print(
                "[green]✓ Updated existing entry in reviews_history.json[/green]"
            )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error updating reviews_history.json: {exc}[/red]")
        return

    elapsed = time.time() - start_time
    console.print(
        f"\n[dim]Total processing time (fix-date only): {elapsed:.2f} seconds[/dim]\n"
    )


def run_hypothesis_only(pdf_path: Path) -> None:
    """
    Ne refait QUE la génération d'hypothèses pour un PDF déjà analysé.

    On réutilise :
      - l'analyse thématique déjà sauvegardée sous data/processed/*_analysis.json
      - l'historique des revues (reviews_history.json)
      - les hypothèses existantes (hypotheses.json)
    """
    start_time = time.time()
    filename = pdf_path.name

    console.rule(f"[bold]Hypothesis-only run for {filename}[/bold]")

    analyzer = ThematicAnalyzer()
    store = KnowledgeStore()
    comparator = TemporalComparator()
    hypo_generator = InvestmentHypothesisGenerator()

    # 1. Charger l'analyse thématique déjà calculée
    try:
        analysis_path = analyzer._processed_analysis_path_for(filename)  # type: ignore[attr-defined]
        if not analysis_path.is_file():
            console.print(
                f"[red]No existing thematic analysis found for {filename} "
                f"({analysis_path}). Run --pdf first.[/red]"
            )
            return
        payload = json.loads(analysis_path.read_text(encoding="utf-8"))
        analysis = payload.get("themes") or {}
        review_date = payload.get("review_date") or time.strftime("%Y-%m-%d")
        console.print(
            f"[green]✓ Loaded existing thematic analysis from {analysis_path}[/green]"
        )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error loading existing analysis: {exc}[/red]")
        return

    # 2. Charger l'historique et les hypothèses existantes
    try:
        history = store.get_all_reviews()
        all_hypotheses = store.get_hypotheses()
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error loading knowledge base: {exc}[/red]")
        history = []
        all_hypotheses = []

    # 3. Charger éventuellement les enseignements des backtests
    backtest_insights = None
    backtest_path = store.kb_dir / "backtest_results.json"
    if backtest_path.is_file():
        try:
            backtest_data = json.loads(backtest_path.read_text(encoding="utf-8"))
            evaluations = backtest_data.get("evaluations") or []
            calibration_stats = {}
            cal_path = store.kb_dir / "calibration_stats.json"
            if cal_path.is_file():
                cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
                calibration_stats = cal_data.get("by_theme") or {}
            backtester = Backtester()
            backtest_insights = backtester.extract_learning_insights(
                evaluations, calibration_stats
            )
            console.print(
                "[yellow]⟳ Injecting lessons from past backtests...[/yellow]"
            )
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]Error loading backtest insights: {exc}[/red]")

    # 4. Préparer la nouvelle revue (sans ré-enregistrer dans l'historique)
    new_review = {
        "filename": filename,
        "review_date": review_date,
        "themes": analysis,
    }

    # 5. TemporalComparator
    try:
        console.print(
            f"[blue]⟳ Comparing with {len(history)} previous reviews...[/blue]"
        )
        temporal_view = comparator.compare_with_history(new_review, history)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error during temporal comparison: {exc}[/red]")
        temporal_view = {
            "first_review": len(history) == 0,
            "intensifying_themes": [],
            "stable_themes": [],
            "declining_themes": [],
            "new_actors": [],
            "recurring_signals": [],
            "narrative_shifts": [],
        }

    # 6. Génération des hypothèses uniquement
    new_hypotheses: list[dict[str, Any]] = []
    try:
        console.print("[blue]⟳ Generating investment hypotheses (hypo-only)...[/blue]")
        new_hypotheses = hypo_generator.generate_hypotheses(
            thematic_analysis=analysis,
            temporal_comparison=temporal_view,
            existing_hypotheses=all_hypotheses,
            backtest_insights=backtest_insights,
            source_review_filename=filename,
        )
        console.print(f"[green]✓ {len(new_hypotheses)} hypotheses generated[/green]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error during hypothesis generation: {exc}[/red]")
        return

    # 7. Sauvegarde des nouvelles hypothèses uniquement
    try:
        for hyp in new_hypotheses:
            store.save_hypothesis(hyp)
        console.print(
            f"[green]✓ {len(new_hypotheses)} new hypotheses saved to knowledge base[/green]"
        )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error saving hypotheses: {exc}[/red]")

    elapsed = time.time() - start_time
    console.print(
        f"\n[dim]Total processing time (hypo-only): {elapsed:.2f} seconds[/dim]\n"
    )


def run_backtest() -> None:
    """Lance le backtest des hypothèses actives et enregistre les résultats."""
    store = KnowledgeStore()
    hypotheses = store.get_hypotheses()
    reviews = store.get_all_reviews()
    if not hypotheses:
        console.print("[yellow]Aucune hypothèse en base; backtest ignoré.[/yellow]")
        return
    if not reviews:
        console.print("[yellow]Aucune revue en base; backtest ignoré.[/yellow]")
        return
    console.print("[blue]⟳ Lancement du backtest...[/blue]")
    backtester = Backtester()
    results = backtester.run_full_backtest(hypotheses, reviews)
    stats = backtester.compute_global_stats(results)
    path = backtester.save_backtest_results(results, stats)
    console.print(f"[green]✓ Backtest terminé — {len(results)} évaluations → {path}[/green]")
    try:
        backtester.get_all_theme_calibrations(results, hypotheses)
        console.print("[green]✓ Calibration par thème mise à jour[/green]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[yellow]Calibration non mise à jour: {exc}[/yellow]")


def run_global_hypotheses_from_kb() -> None:
    """
    Génère des hypothèses d'investissement globales à partir de toute la base
    de connaissances (reviews_history.json), en consolidant les signaux par thème.
    """
    store = KnowledgeStore()
    kb_dir = store.kb_dir

    hypotheses = store.get_hypotheses()
    history = store.get_all_reviews()

    if not history:
        console.print("[red]Aucune revue en base, impossible de générer des hypothèses globales.[/red]")
        return

    # Charger éventuellement les enseignements des backtests pour guider la génération
    backtest_insights = None
    backtest_path = kb_dir / "backtest_results.json"
    if backtest_path.is_file():
        try:
            backtest_data = json.loads(backtest_path.read_text(encoding="utf-8"))
            evaluations = backtest_data.get("evaluations") or []
            calibration_stats = {}
            cal_path = kb_dir / "calibration_stats.json"
            if cal_path.is_file():
                cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
                calibration_stats = cal_data.get("by_theme") or {}
            backtester = Backtester()
            backtest_insights = backtester.extract_learning_insights(
                evaluations, calibration_stats
            )
            console.print(
                "[yellow]⟳ Injecting lessons from past backtests into global generation...[/yellow]"
            )
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]Error loading backtest insights: {exc}[/red]")

    console.print("[blue]⟳ Consolidating themes across all reviews...[/blue]")
    consolidator = ThemeConsolidator(kb_dir=kb_dir)
    consolidated = consolidator.build_buckets(max_reviews_per_theme=5)
    if not consolidated:
        console.print("[red]Aucun thème consolidé trouvé ; vérifiez reviews_history.json.[/red]")
        return
    console.print(f"[green]✓ {len(consolidated)} thematic buckets built[/green]")

    # Pour rester dans les limites de tokens, on ne garde que les thèmes
    # les plus "riches" (en signaux) et on génère en une seule passe compacte.
    # On trie les thèmes par nombre de signaux décroissant et on prend les 3 premiers.
    sorted_themes = sorted(
        consolidated.items(),
        key=lambda kv: len(kv[1].get("signals") or []),
        reverse=True,
    )
    top_n = 3
    reduced_consolidated: Dict[str, Any] = {
        theme: data for theme, data in sorted_themes[:top_n]
    }
    console.print(
        f"[blue]Using top {len(reduced_consolidated)} themes for global generation to stay within token limits.[/blue]"
    )

    generator = InvestmentHypothesisGenerator()
    console.print("[blue]⟳ Generating global, cross-review investment hypotheses...[/blue]")
    try:
        new_hypotheses = generator.generate_hypotheses_from_kb(
            consolidated_themes=reduced_consolidated,
            existing_hypotheses=hypotheses,
            backtest_insights=backtest_insights,
        )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error during global hypothesis generation: {exc}[/red]")
        return

    if not new_hypotheses:
        console.print("[yellow]Aucune nouvelle hypothèse globale générée.[/yellow]")
        return

    console.print(f"[green]✓ {len(new_hypotheses)} global hypotheses generated[/green]")

    try:
        for hyp in new_hypotheses:
            store.save_hypothesis(hyp)
        console.print(
            f"[green]✓ {len(new_hypotheses)} global hypotheses saved to knowledge base[/green]"
        )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error saving global hypotheses: {exc}[/red]")


def run_polymarket_pipeline() -> None:
    """
    Nouvelle pipeline Polymarket orientée marchés :
      1) charge les sujets & hypothèses
      2) lance PolymarketConnector.run_full_polymarket_analysis
      3) affiche un tableau Rich récapitulatif
      4) envoie les alertes email via AlertManager.
    """
    store = KnowledgeStore()
    kb_dir = store.kb_dir

    subjects_path = kb_dir / "subject_blocks.json"
    hypos_path = kb_dir / "hypotheses.json"

    if not subjects_path.is_file() or not hypos_path.is_file():
        console.print(
            "[red]Fichiers subject_blocks.json ou hypotheses.json introuvables "
            "dans data/knowledge_base/[/red]"
        )
        return

    try:
        subject_blocks = json.loads(subjects_path.read_text(encoding="utf-8"))
        hypotheses = json.loads(hypos_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Erreur de chargement des données Polymarket: {exc}[/red]")
        return

    if not isinstance(subject_blocks, list) or not isinstance(hypotheses, list):
        console.print("[red]Formats invalides pour subject_blocks.json ou hypotheses.json[/red]")
        return

    reviews = store.get_all_reviews()

    # Optionnel : rafraîchir l'ingestion web si elle est trop ancienne
    try:
        log = get_last_web_ingestion_stats()
    except Exception:
        log = None
    should_run_web = False
    if log and isinstance(log, dict):
        last_run = str(log.get("last_run") or "")
        try:
            dt = datetime.fromisoformat(last_run.replace("Z", "+00:00"))
            if datetime.utcnow() - dt > timedelta(hours=23):
                should_run_web = True
        except Exception:
            should_run_web = False
    else:
        should_run_web = True

    if should_run_web:
        console.print(
            "[yellow]⟳ Running web ingestion before Polymarket analysis...[/yellow]"
        )
        try:
            ingester = WebIngester()
            web_stats = ingester.run_daily_ingestion(subject_blocks=subject_blocks)
            # recharger les subject_blocks pour inclure les mises à jour sur disque
            try:
                subject_blocks = json.loads(subjects_path.read_text(encoding="utf-8"))
            except Exception:
                pass
            console.print(
                "[green]✓ Web ingestion complete before Polymarket: "
                f"{web_stats.get('facts_added', 0)} facts added[/green]"
            )
        except Exception as exc:  # noqa: BLE001
            console.print(
                f"[red]Erreur lors de l'ingestion web préalable: {exc}[/red]"
            )

    connector = PolymarketConnector()

    console.print("[blue]⟳ Lancement de l'analyse Polymarket orientée marchés...[/blue]")
    try:
        results = connector.run_full_polymarket_analysis(
            subject_blocks=subject_blocks,
        )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Erreur lors de l'analyse Polymarket: {exc}[/red]")
        return

    if not results:
        console.print("[yellow]Aucun marché Polymarket intéressant trouvé.[/yellow]")
        return

    table = Table(title="Opportunités Polymarket")
    table.add_column("Tier")
    table.add_column("Position")
    table.add_column("Question (50c)")
    table.add_column("SPE %", justify="right")
    table.add_column("Marché %", justify="right")
    table.add_column("Écart", justify="right")
    table.add_column("Confiance", justify="right")
    table.add_column("Volume", justify="right")

    tier_counts = {"A": 0, "B": 0, "C": 0, "D": 0}
    alerts_sent = False

    for r in results:
        tier = str(r.get("opportunity_tier") or "").upper()
        tier_counts[tier] = tier_counts.get(tier, 0) + 1

        question = str(r.get("market_question") or "")
        q_short = question[:50] + ("…" if len(question) > 50 else "")

        rec = str(r.get("recommended_position") or "SKIP").upper()
        if rec == "YES":
            position = "OUI"
        elif rec == "NO":
            position = "NON"
        else:
            position = "SKIP"

        tool_prob = float(r.get("spe") or 0.0) * 100
        market_prob = float(r.get("market_probability") or 0.0) * 100
        score = float(r.get("divergence_score") or 0.0) * 100
        confidence = float(r.get("analysis_confidence") or 0.0) * 100
        volume = 0.0

        if tier == "A":
            style = "gold1"
        elif tier == "B":
            style = "bright_blue"
        elif tier == "C":
            style = "white"
        else:
            style = "grey50"

        table.add_row(
            f"[{style}]{tier}[/{style}]",
            f"[{style}]{position}[/{style}]",
            f"[{style}]{q_short}[/{style}]",
            f"[{style}]{tool_prob:.1f}[/{style}]",
            f"[{style}]{market_prob:.1f}[/{style}]",
            f"[{style}]{score:.1f}[/{style}]",
            f"[{style}]{confidence:.0f}%[/{style}]",
            f"[{style}]{volume:,.0f}[/{style}]",
        )

    console.print(table)

    # Les alertes sont déjà gérées dans PolymarketConnector.run_full_polymarket_analysis.
    alerts_sent = False

    total = len(results)
    console.print(
        f"\n[dim]Total analysé: {total} — Tier A: {tier_counts.get('A',0)}, "
        f"Tier B: {tier_counts.get('B',0)}, Tier C: {tier_counts.get('C',0)}, "
        f"Tier D: {tier_counts.get('D',0)} — Alertes envoyées: {alerts_sent}[/dim]"
    )


def run_alert_test() -> None:
    """
    Envoie un email de test avec une opportunité Polymarket fictive.
    """
    fake = [
        {
            "market_id": "test_market_id",
            "market_question": "Test market — Ceci est un email de test",
            "market_probability": 0.30,
            "calculated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "spe": 0.75,
            "coverage_score": 0.8,
            "coverage_detail": {
                "relevant_subjects_found": 3,
                "total_facts_used": 18,
                "reviews_covering_topic": 4,
                "most_recent_review": 99,
            },
            "spe_rationale": "Sur la base de ces faits de test, nous estimons qu'un scénario positif est nettement plus probable.",
            "key_facts_used": [
                {
                    "fact": "Fait 1 — Exemple de signal favorable.",
                    "source": "Octogone_72.pdf",
                    "impact": "increases_probability",
                },
                {
                    "fact": "Fait 2 — Exemple de convergence de signaux.",
                    "source": "Octogone_73.pdf",
                    "impact": "increases_probability",
                },
                {
                    "fact": "Fait 3 — Exemple de soutien macro.",
                    "source": "Octogone_74.pdf",
                    "impact": "increases_probability",
                },
            ],
            "key_uncertainty": "Cette opportunité est fictive : les paramètres réels de marché peuvent différer.",
            "resolution_signal": "Réception effective de cet email de test par l'utilisateur.",
            "divergence_score": 0.45,
            "divergence_direction": "tool_more_bullish",
            "opportunity_tier": "A",
            "recommended_position": "YES",
        }
    ]

    alert_manager = AlertManager()
    console.print("[blue]⟳ Envoi d'un email de test Polymarket...[/blue]")
    sent = alert_manager.send_alert(fake)
    if sent:
        console.print("[green]✓ Email de test envoyé.[/green]")
    else:
        console.print(
            "[red]Impossible d'envoyer l'email de test. Vérifiez la configuration SMTP et les variables ALERT_EMAIL_*.[/red]"
        )


def run_web_ingestion_once() -> Dict[str, Any]:
    """
    Lance une ingestion web unique et affiche un résumé Rich.
    """
    store = KnowledgeStore()
    kb_dir = store.kb_dir
    subjects_path = kb_dir / "subject_blocks.json"
    subject_blocks: list[dict[str, Any]] = []
    if subjects_path.is_file():
        try:
            subject_blocks = json.loads(subjects_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            console.print(
                f"[red]Erreur de chargement de subject_blocks.json pour l'ingestion web: {exc}[/red]"
            )
            subject_blocks = []

    ingester = WebIngester()
    console.print("[blue]⟳ Lancement de l'ingestion web (Reuters, FT, Bloomberg)...[/blue]")
    stats = ingester.run_daily_ingestion(subject_blocks=subject_blocks)

    from rich.table import Table as _Table

    table = _Table(
        title="Ingestion web — récapitulatif",
        show_lines=False,
        expand=False,
    )
    table.add_column("Source")
    table.add_column("Fetched", justify="right")
    table.add_column("Kept", justify="right")
    table.add_column("Analyzed", justify="right")
    table.add_column("Facts added", justify="right")

    total_facts = int(stats.get("facts_added") or 0)
    sources = stats.get("sources") or {}
    for skey in ["reuters", "bloomberg", "ft"]:
        src_stats = sources.get(skey) or {}
        fetched = int(src_stats.get("fetched") or 0)
        kept = int(src_stats.get("kept") or 0)
        analyzed = int(src_stats.get("analyzed") or 0)
        table.add_row(
            skey.capitalize(),
            str(fetched),
            str(kept),
            str(analyzed),
            str(total_facts if analyzed else 0),
        )

    console.print(table)

    enriched = stats.get("subjects_enriched") or []
    new_subjects = stats.get("new_subjects_created") or []
    if enriched:
        console.print(
            "[green]✓ Sujets enrichis par le web:[/green] "
            + ", ".join(str(s) for s in enriched)
        )
    if new_subjects:
        console.print(
            "[yellow]✓ Nouveaux sujets issus du web:[/yellow] "
            + ", ".join(str(s) for s in new_subjects)
        )

    return stats


def watch_web_ingestion() -> None:
    """
    Planifie une ingestion web quotidienne et reste en exécution.
    """
    hour_str = os.getenv("WEB_INGESTION_HOUR", "08")
    try:
        hour_int = int(hour_str)
    except Exception:
        hour_int = 8
    hour_int = max(0, min(23, hour_int))
    hour_str = f"{hour_int:02d}"

    def _job() -> None:
        try:
            run_web_ingestion_once()
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]Erreur lors de l'ingestion web planifiée: {exc}[/red]")

    schedule.every().day.at(f"{hour_str}:00").do(_job)
    console.print(
        f"[green]✓ Web ingestion scheduled daily at {hour_str}:00[/green]"
    )
    console.print("[blue]⟳ Watch-web mode en cours (Ctrl+C pour arrêter)...[/blue]")

    try:
        while True:
            schedule.run_pending()
            time.sleep(30)
    except KeyboardInterrupt:
        console.print("\n[dim]Watch-web mode interrupted by user.[/dim]")


def main() -> None:
    args = parse_args()

    if args.backtest:
        run_backtest()
    elif args.hypo_from_kb:
        run_global_hypotheses_from_kb()
    elif getattr(args, "fix_date", None):
        pdf_path = Path(args.fix_date)
        if not pdf_path.is_file():
            console.print(f"[red]PDF not found: {pdf_path}[/red]")
            sys.exit(1)
        run_fix_date_only(pdf_path)
    elif args.polymarket:
        run_polymarket_pipeline()
    elif args.alert_test:
        run_alert_test()
    elif args.ingest_web:
        run_web_ingestion_once()
    elif args.watch_web:
        watch_web_ingestion()
    elif args.hypo_only:
        pdf_path = Path(args.hypo_only)
        if not pdf_path.is_file():
            console.print(f"[red]PDF not found: {pdf_path}[/red]")
            sys.exit(1)
        run_hypothesis_only(pdf_path)
    elif args.pdf:
        pdf_path = Path(args.pdf)
        if not pdf_path.is_file():
            console.print(f"[red]PDF not found: {pdf_path}[/red]")
            sys.exit(1)
        run_pipeline_for_pdf(pdf_path)
    elif args.watch:
        watch_mode()
    else:
        console.print(
            "[red]You must provide --pdf, --watch, --backtest, --hypo-only, "
            "--hypo-from-kb, --fix-date, --polymarket or --alert-test[/red]"
        )
        sys.exit(1)


def _extract_review_number_from_path(path: Path) -> int:
    """
    Extrait le numéro de revue (ex: '69' dans 'Octogone 69.pdf').
    Utilise la première séquence de chiffres trouvée, ou 0 si rien.
    """
    match = re.search(r"\d+", path.name)
    if not match:
        return 0
    try:
        return int(match.group(0))
    except ValueError:
        return 0


if __name__ == "__main__":
    main()

