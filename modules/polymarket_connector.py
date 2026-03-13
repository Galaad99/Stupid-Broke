from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import requests
from openai import OpenAI
from rich.console import Console

from config import MODEL, OPENAI_API_KEY
from modules.alert_manager import AlertManager
from modules.spe_calculator import SPECalculator, get_spe_summary_stats


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
KB_DIR = DATA_DIR / "knowledge_base"
KB_DIR.mkdir(parents=True, exist_ok=True)

POLYMARKET_BASE_URL = "https://gamma-api.polymarket.com"
POLYMARKET_ANALYSIS_PATH = KB_DIR / "polymarket_analysis.json"

console = Console()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


class PolymarketConnector:
    """
    Connecteur à l'API publique de Polymarket, orienté marchés.
    """

    def __init__(self) -> None:
        self.base_url = POLYMARKET_BASE_URL
        if not OPENAI_API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY non défini. Impossible d'utiliser PolymarketConnector."
            )
        # Conservé pour compatibilité si besoin futur, même si SPECalculator
        # utilise sa propre instance OpenAI.
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.model = MODEL or "gpt-4o-mini"

    # ------------------------------------------------------------------
    # STEP 1 — Fetch & filtrage des marchés Polymarket
    # ------------------------------------------------------------------
    def fetch_trending_markets(self) -> List[Dict[str, Any]]:
        """
        Récupère les marchés trendés sur Polymarket, puis filtre
        pour ne garder que les marchés vraiment intéressants.
        """
        url = f"{self.base_url}/markets"
        params = {
            "active": "true",
            "closed": "false",
            "limit": "500",
        }
        try:
            resp = requests.get(url, params=params, timeout=20)
            resp.raise_for_status()
            data: Any = resp.json()
        except Exception as e:
            console.print(f"[red]API Polymarket indisponible: {e}[/red]")
            data = None

        items = (
            data
            if isinstance(data, list)
            else (data.get("markets") if isinstance(data, dict) else [])
        ) or []
        if not items:
            console.print(
                "[yellow]Aucun marché brut reçu de l'API (réponse vide ou format inattendu).[/yellow]"
            )
            return []

        geopolitics_kw = [
            "war",
            "conflict",
            "military",
            "sanction",
            "nuclear",
            "treaty",
            "invasion",
            "coup",
            "election",
            "president",
            "minister",
            "diplomat",
            "nato",
            "un ",
            "israel",
            "iran",
            "russia",
            "china",
            "ukraine",
            "taiwan",
            "gaza",
            "palestine",
            "syria",
            "afghanistan",
            "venezuela",
            "congo",
        ]
        economics_kw = [
            "gdp",
            "recession",
            "inflation",
            "rate",
            "fed",
            "ecb",
            "tariff",
            "trade",
            "dollar",
            "euro",
            "yuan",
            "oil",
            "gas",
            "commodity",
            "opec",
            "imf",
            "world bank",
            "debt",
            "deficit",
            "unemployment",
        ]
        technology_kw = [
            "ai",
            "artificial intelligence",
            "openai",
            "google",
            "meta",
            "apple",
            "microsoft",
            "nvidia",
            "chip",
            "semiconductor",
            "regulation",
            "antitrust",
            "crypto",
            "bitcoin",
            "blockchain",
            "quantum",
        ]
        industry_kw = [
            "merger",
            "acquisition",
            "ipo",
            "bankruptcy",
            "strike",
            "supply chain",
            "manufacturing",
            "energy",
            "renewable",
            "nuclear",
            "ev ",
            "spacex",
        ]
        finance_kw = [
            "stock",
            "market",
            "crash",
            "rally",
            "s&p",
            "nasdaq",
            "hedge fund",
            "interest rate",
            "bond",
            "yield",
            "currency",
            "gold",
            "silver",
        ]

        def detect_theme(question: str) -> str:
            q = question.lower()
            if any(k in q for k in geopolitics_kw):
                return "Geopolitics"
            if any(k in q for k in economics_kw):
                return "Economics"
            if any(k in q for k in technology_kw):
                return "Technology"
            if any(k in q for k in industry_kw):
                return "Industry"
            if any(k in q for k in finance_kw):
                return "Finance"
            return ""

        markets: List[Dict[str, Any]] = []
        for raw in items:
            try:
                market_id = str(raw.get("id") or raw.get("_id") or "")
                if not market_id:
                    continue

                question = str(
                    raw.get("question") or raw.get("title") or raw.get("slug") or ""
                ).strip()
                if not question:
                    continue

                # Polymarket Gamma API: proba "Yes" vient de outcomePrices (string JSON) ou yesPrice
                prob = raw.get("yesPrice") or raw.get("probability")
                if prob is None:
                    prices = raw.get("prices") or []
                    if isinstance(prices, list) and prices:
                        prob = prices[0]
                    else:
                        outcome_prices = raw.get("outcomePrices")
                        if isinstance(outcome_prices, str):
                            try:
                                parsed = json.loads(outcome_prices)
                                if isinstance(parsed, list) and parsed:
                                    prob = parsed[0]
                            except (json.JSONDecodeError, TypeError):
                                pass
                        elif isinstance(outcome_prices, list) and outcome_prices:
                            prob = outcome_prices[0]
                probability = _safe_float(prob, default=-1.0)
                if not (0.0 <= probability <= 1.0):
                    continue

                volume = _safe_float(
                    raw.get("volume") or raw.get("volume24h") or 0.0
                )
                if volume <= 10_000:
                    continue

                theme = detect_theme(question)
                if not theme:
                    continue

                if probability < 0.05 or probability > 0.95:
                    continue

                end_date = str(raw.get("endDate") or raw.get("closeDate") or "") or ""
                category = str(raw.get("category") or "").strip() or "Other"

                markets.append(
                    {
                        "id": market_id,
                        "question": question,
                        "probability": float(probability),
                        "volume": float(volume),
                        "end_date": end_date,
                        "category": category,
                        "detected_theme": theme,
                    }
                )
            except Exception:
                continue

        if not markets:
            if items:
                console.print(
                    "[yellow]Aucun marché n'a passé les filtres (volume>10k, thème, 0.05<proba<0.95). "
                    "Vérifiez le format API ou assouplissez les critères.[/yellow]"
                )
            return []

        max_volume = max(_safe_float(m["volume"], 0.0) for m in markets) or 1.0
        for m in markets:
            vol = _safe_float(m["volume"], 0.0)
            m["liquidity_score"] = min(vol / max_volume, 1.0)

        markets.sort(key=lambda m: _safe_float(m["volume"], 0.0), reverse=True)
        return markets[:50]

    # ------------------------------------------------------------------
    # STEP 2 — Sélection des marchés les plus intéressants
    # ------------------------------------------------------------------
    def select_top_markets(
        self, markets: List[Dict[str, Any]], top_n: int = 15
    ) -> List[Dict[str, Any]]:
        if not markets:
            return []

        max_volume = max(_safe_float(m.get("volume"), 0.0) for m in markets) or 1.0
        max_log = math.log10(max_volume) if max_volume > 0 else 1.0
        if max_log <= 0:
            max_log = 1.0

        for m in markets:
            volume = _safe_float(m.get("volume"), 0.0)
            probability = _safe_float(m.get("probability"), 0.0)
            volume_weight = math.log10(max(volume, 1.0)) / max_log
            uncertainty_weight = 1.0 - abs(probability - 0.5) * 2.0
            m["interest_score"] = max(volume_weight, 0.0) * max(
                min(uncertainty_weight, 1.0), 0.0
            )

        markets_sorted = sorted(
            markets,
            key=lambda m: _safe_float(m.get("interest_score"), 0.0),
            reverse=True,
        )
        selected = markets_sorted[:top_n]

        from rich.table import Table

        table = Table(
            title="Top marchés Polymarket sélectionnés",
            show_lines=False,
            expand=False,
        )
        table.add_column("Rank", justify="right")
        table.add_column("Question (50c)")
        table.add_column("Probabilité", justify="right")
        table.add_column("Volume", justify="right")
        table.add_column("Thème")
        for idx, m in enumerate(selected, start=1):
            q_short = m.get("question", "")[:50] + (
                "…" if len(m.get("question", "")) > 50 else ""
            )
            prob = _safe_float(m.get("probability"), 0.0) * 100
            vol = _safe_float(m.get("volume"), 0.0)
            theme = str(m.get("detected_theme") or "")
            table.add_row(
                str(idx),
                q_short,
                f"{prob:.1f}%",
                f"{vol:,.0f}",
                theme,
            )
        console.print(table)
        return selected

    # ------------------------------------------------------------------
    # STEP 3 & 4 — SPE + alertes
    # ------------------------------------------------------------------
    def run_full_polymarket_analysis(
        self,
        subject_blocks: List[Dict[str, Any]],
        *args: Any,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """
        Pipeline complet Polymarket basé sur le SPE :
          1) fetch_trending_markets
          2) select_top_markets
          3) SPECalculator.run_full_spe_analysis
          4) AlertManager.send_alert
          5) Sauvegarde dans polymarket_analysis.json

        Les paramètres supplémentaires sont ignorés pour compatibilité
        avec les anciens appels qui passaient des hypothèses ou des revues.
        """
        console.print("[blue]⟳ Fetching Polymarket markets...[/blue]")
        markets = self.fetch_trending_markets()
        console.print(f"[green]✓ {len(markets)} markets after filtering[/green]")
        if not markets:
            payload = {
                "last_updated": datetime.utcnow()
                .isoformat(timespec="seconds")
                .replace("+00:00", "Z"),
                "markets_fetched": 0,
                "markets_analyzed": 0,
                "spe_results": [],
                "summary_stats": {
                    "total_analyzed": 0,
                    "tier_a": 0,
                    "tier_b": 0,
                    "tier_c": 0,
                    "tier_d": 0,
                    "avg_coverage": 0.0,
                    "avg_divergence": 0.0,
                    "skipped_low_coverage": 0,
                },
            }
            POLYMARKET_ANALYSIS_PATH.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return []

        console.print("[blue]⟳ Selecting top 15 markets...[/blue]")
        top_markets = self.select_top_markets(markets, top_n=15)

        # STEP 3 — SPE complet pour chaque marché
        spe_calculator = SPECalculator()
        spe_results = spe_calculator.run_full_spe_analysis(
            markets=top_markets, subject_blocks=subject_blocks
        )

        # STEP 4 — Alertes email basées sur le SPE
        alert_manager = AlertManager()
        alert_manager.send_alert(spe_results)

        # STEP 5 — Sauvegarde combinée
        summary_stats = get_spe_summary_stats(spe_results)

        payload = {
            "last_updated": datetime.utcnow()
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z"),
            "markets_fetched": len(markets),
            "markets_analyzed": len(spe_results),
            "spe_results": spe_results,
            "summary_stats": summary_stats,
        }
        POLYMARKET_ANALYSIS_PATH.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return spe_results

