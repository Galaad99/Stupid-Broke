import argparse
import re
import sys
import time
from pathlib import Path
from typing import Set

from rich.console import Console
from rich.table import Table

from modules.pdf_extractor import PDFExtractor
from modules.thematic_analyzer import ThematicAnalyzer
from modules.knowledge_store import KnowledgeStore
from modules.temporal_comparator import TemporalComparator
from modules.investment_hypothesis import InvestmentHypothesisGenerator
from modules.report_generator import ReportGenerator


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

    # new review structure, aligned with *_analysis.json
    new_review = {
        "filename": filename,
        "review_date": time.strftime("%Y-%m-%d"),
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


def main() -> None:
    args = parse_args()

    if args.pdf:
        pdf_path = Path(args.pdf)
        if not pdf_path.is_file():
            console.print(f"[red]PDF not found: {pdf_path}[/red]")
            sys.exit(1)
        run_pipeline_for_pdf(pdf_path)
    elif args.watch:
        watch_mode()
    else:
        console.print("[red]You must provide either --pdf or --watch[/red]")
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

