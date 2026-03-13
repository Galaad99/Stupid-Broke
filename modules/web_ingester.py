from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import feedparser
from newspaper import Article
from openai import OpenAI
from rich.console import Console

from config import MODEL, OPENAI_API_KEY


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
KB_DIR = DATA_DIR / "knowledge_base"
KB_DIR.mkdir(parents=True, exist_ok=True)

SUBJECT_BLOCKS_PATH = KB_DIR / "subject_blocks.json"
WEB_INGESTION_LOG_PATH = KB_DIR / "web_ingestion_log.json"

console = Console()


SOURCES: Dict[str, Dict[str, Any]] = {
    "reuters": {
        "name": "Reuters",
        "rss_feeds": [
            "https://feeds.reuters.com/reuters/worldNews",
            "https://feeds.reuters.com/reuters/businessNews",
            "https://feeds.reuters.com/reuters/technologyNews",
            "https://feeds.reuters.com/reuters/UKdomesticNews",
        ],
        "base_url": "https://reuters.com",
        "paywall": False,
    },
    "bloomberg": {
        "name": "Bloomberg",
        "rss_feeds": [
            "https://feeds.bloomberg.com/markets/news.rss",
            "https://feeds.bloomberg.com/technology/news.rss",
            "https://feeds.bloomberg.com/politics/news.rss",
        ],
        "base_url": "https://bloomberg.com",
        "paywall": True,  # will use title + description only
    },
    "ft": {
        "name": "Financial Times",
        "rss_feeds": [
            "https://www.ft.com/rss/home",
            "https://www.ft.com/rss/markets",
            "https://www.ft.com/rss/world",
        ],
        "base_url": "https://ft.com",
        "paywall": True,  # will use title + description only
    },
}


THEME_KEYWORDS: Dict[str, List[str]] = {
    "Geopolitics": [
        "war",
        "conflict",
        "sanction",
        "nuclear",
        "treaty",
        "invasion",
        "coup",
        "NATO",
        "UN",
        "diplomatic",
        "geopolit",
        "tension",
        "alliance",
        "military",
    ],
    "Economics": [
        "GDP",
        "recession",
        "inflation",
        "interest rate",
        "Fed",
        "ECB",
        "tariff",
        "trade",
        "IMF",
        "debt",
        "unemployment",
        "fiscal",
        "monetary",
        "economy",
    ],
    "Energy & Commodities": [
        "oil",
        "gas",
        "OPEC",
        "energy",
        "commodity",
        "lithium",
        "copper",
        "gold",
        "rare earth",
        "pipeline",
        "LNG",
        "renewable",
        "coal",
    ],
    "Technology": [
        "AI",
        "artificial intelligence",
        "semiconductor",
        "chip",
        "OpenAI",
        "Google",
        "Microsoft",
        "NVIDIA",
        "quantum",
        "cyber",
        "regulation",
        "antitrust",
        "crypto",
        "blockchain",
        "tech",
    ],
    "Military & Defense": [
        "military",
        "defense",
        "army",
        "weapon",
        "missile",
        "NATO",
        "troops",
        "warfare",
        "Pentagon",
        "arms",
    ],
    "Financial Markets": [
        "stock",
        "market",
        "rally",
        "crash",
        "S&P",
        "Nasdaq",
        "hedge fund",
        "bond",
        "yield",
        "IPO",
        "merger",
        "acquisition",
        "earnings",
        "Fed rate",
    ],
    "Industrial Transformation": [
        "supply chain",
        "manufacturing",
        "EV",
        "battery",
        "factory",
        "reshoring",
        "industrial",
        "SpaceX",
        "automation",
        "robot",
        "infrastructure",
    ],
}


def _now_iso() -> str:
    return datetime.utcnow().isoformat(timespec="seconds").replace("+00:00", "Z")


def _load_subject_blocks() -> List[Dict[str, Any]]:
    if not SUBJECT_BLOCKS_PATH.is_file():
        return []
    try:
        data = json.loads(SUBJECT_BLOCKS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except Exception:
        pass
    return []


def _save_subject_blocks(subject_blocks: List[Dict[str, Any]]) -> None:
    SUBJECT_BLOCKS_PATH.write_text(
        json.dumps(subject_blocks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _normalize_text(s: str) -> str:
    return s or ""


def fetch_rss_articles(source_key: str) -> List[Dict[str, Any]]:
    source = SOURCES.get(source_key)
    if not source:
        return []

    name = str(source.get("name") or source_key)
    rss_feeds: List[str] = list(source.get("rss_feeds") or [])
    paywall = bool(source.get("paywall", False))

    cutoff = datetime.utcnow() - timedelta(hours=48)
    articles: Dict[str, Dict[str, Any]] = {}

    for feed_url in rss_feeds:
        try:
            parsed = feedparser.parse(feed_url)
        except Exception:
            continue
        for entry in getattr(parsed, "entries", []):
            url = _normalize_text(getattr(entry, "link", "") or entry.get("link", ""))
            if not url:
                continue
            if url in articles:
                continue

            title = _normalize_text(
                getattr(entry, "title", "") or entry.get("title", "")
            )
            description = _normalize_text(
                getattr(entry, "summary", "") or entry.get("summary", "")
            )

            published_raw = (
                getattr(entry, "published", "")
                or getattr(entry, "updated", "")
                or entry.get("published", "")
                or entry.get("updated", "")
            )
            published_iso = ""
            if published_raw:
                try:
                    # feedparser normalises into parsed.published_parsed when possible
                    if getattr(entry, "published_parsed", None):
                        dt = datetime(*entry.published_parsed[:6])
                    else:
                        dt = datetime.fromisoformat(published_raw)  # type: ignore[arg-type]
                    published_iso = dt.isoformat(timespec="seconds").replace(
                        "+00:00", "Z"
                    )
                except Exception:
                    published_iso = ""

            # Skip if older than 48h when we can parse a date
            if published_iso:
                try:
                    dt = datetime.fromisoformat(
                        published_iso.replace("Z", "+00:00")
                    )
                    if dt < cutoff:
                        continue
                except Exception:
                    pass

            articles[url] = {
                "title": title,
                "description": description,
                "url": url,
                "published": published_iso,
                "source": name,
                "source_key": source_key,
                "paywall": paywall,
            }

    console.print(
        f"[blue]⟳ {name}: {len(articles)} articles fetched[/blue]"
    )
    return list(articles.values())


def _build_subject_keyword_index(
    subject_blocks: List[Dict[str, Any]]
) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    names_by_id: Dict[str, str] = {}
    keywords_by_id: Dict[str, List[str]] = {}

    for sb in subject_blocks:
        sid = str(
            sb.get("id")
            or sb.get("subject_id")
            or sb.get("subject_name")
            or sb.get("name")
            or ""
        )
        if not sid:
            continue
        name = str(sb.get("subject_name") or sb.get("name") or sid)
        names_by_id[sid] = name

        tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9']{3,}", name)
        theme = str(sb.get("theme") or "")
        if theme:
            tokens.extend(
                re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9']{3,}", theme)
            )
        keywords_by_id[sid] = [t.lower() for t in tokens]

    return names_by_id, keywords_by_id


def filter_relevant_articles(
    articles: List[Dict[str, Any]], subject_blocks: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    if not articles:
        return []

    names_by_id, keywords_by_id = _build_subject_keyword_index(subject_blocks)

    def match_themes(text: str) -> List[str]:
        text_low = text.lower()
        matched: List[str] = []
        for theme, kws in THEME_KEYWORDS.items():
            count = 0
            for kw in kws:
                if kw.lower() in text_low:
                    count += 1
            if count >= 2:
                matched.append(theme)
        return matched

    def match_subjects(text: str) -> List[str]:
        text_low = text.lower()
        matched_ids: List[str] = []
        for sid, kws in keywords_by_id.items():
            if any(kw in text_low for kw in kws):
                matched_ids.append(sid)
        return matched_ids

    kept: List[Dict[str, Any]] = []
    for art in articles:
        title = str(art.get("title") or "")
        desc = str(art.get("description") or "")
        blob = f"{title}\n{desc}"

        matched_themes = match_themes(blob)
        matched_subjects = match_subjects(blob)

        if not matched_themes and not matched_subjects:
            continue

        # Relevance score: simple keyword density proxy
        words = re.findall(r"\w+", blob)
        n_words = max(len(words), 1)
        density = 0.0
        for theme in matched_themes:
            density += len(THEME_KEYWORDS.get(theme, []))
        density = min(density / (n_words * 0.05), 1.0)

        art = dict(art)
        art["matched_themes"] = matched_themes
        art["matched_subjects"] = matched_subjects
        art["relevance_score"] = float(density)
        kept.append(art)

    kept.sort(key=lambda a: float(a.get("relevance_score") or 0.0), reverse=True)

    per_source: Dict[str, List[Dict[str, Any]]] = {}
    for art in kept:
        skey = str(art.get("source_key") or "")
        per_source.setdefault(skey, []).append(art)

    filtered: List[Dict[str, Any]] = []
    for skey, arts in per_source.items():
        limited = arts[:30]
        filtered.extend(limited)
        console.print(
            f"[green]✓ {len(limited)} relevant articles kept from {SOURCES.get(skey, {}).get('name', skey)}[/green]"
        )

    return filtered


def extract_article_content(article: Dict[str, Any]) -> str:
    paywall = bool(article.get("paywall"))
    title = str(article.get("title") or "")
    description = str(article.get("description") or "")
    url = str(article.get("url") or "")

    if paywall:
        return f"{title} — {description}"

    if not url:
        return description

    try:
        a = Article(url)
        a.download()
        a.parse()
        text = a.text or ""
        if not text:
            return description
        return text[:3000]
    except Exception:
        return description


class WebIngester:
    def __init__(self) -> None:
        if not OPENAI_API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY non défini. Impossible d'utiliser WebIngester."
            )
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.model = MODEL or "gpt-4o-mini"

    def _build_subjects_summary(
        self, subject_blocks: List[Dict[str, Any]]
    ) -> str:
        lines: List[str] = []
        for sb in subject_blocks:
            name = str(sb.get("subject_name") or sb.get("name") or "")
            theme = str(sb.get("theme") or "")
            oneliner = str(sb.get("oneliner") or "")
            if not name:
                continue
            snippet = f"{name} — {theme}" if theme else name
            if oneliner:
                snippet += f" | {oneliner}"
            lines.append(snippet)
        return "\n".join(lines) if lines else "(aucun sujet suivi)"

    def analyze_article(
        self, article: Dict[str, Any], subject_blocks: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        title = str(article.get("title") or "")
        source = str(article.get("source") or "")
        published = str(article.get("published") or "")
        content = extract_article_content(article)

        subjects_summary = self._build_subjects_summary(subject_blocks)

        prompt = (
            "Given this news article:\n"
            f"Title: {title}\n"
            f"Source: {source}\n"
            f"Date: {published}\n"
            f"Content: {content}\n\n"
            "And these currently tracked subjects:\n"
            f"{subjects_summary}\n\n"
            "Extract structured information:\n"
            "1. Which tracked subjects does this article relate to? (match by topic, not just exact name)\n"
            "2. What are the 2-3 most important new facts? Each fact must be specific and attributable.\n"
            "3. Which actors are mentioned?\n"
            "4. Does this article suggest any signals for our themes?\n\n"
            "Return only valid JSON:\n"
            "{\n"
            "  'relevant_subject_ids': [str],\n"
            "  'new_subject_name': str | null,\n"
            "  'new_subject_theme': str | null,\n"
            "  'facts': [\n"
            "    {\n"
            "      'fact': str,\n"
            "      'impact': 'confirms_trend' | 'contradicts_trend' | 'neutral'\n"
            "    }\n"
            "  ],\n"
            "  'actors': [str],\n"
            "  'signals': [str]\n"
            "}\n\n"
            "If the article contains no significant new information for any tracked subject, return null."
        )

        raw = ""
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            raw = resp.choices[0].message.content or ""
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]Erreur d'analyse d'article web: {exc}[/red]")
            return None

        if not raw:
            return None

        sanitized = raw.replace("'", '"')
        try:
            data = json.loads(sanitized)
        except json.JSONDecodeError:
            try:
                start = sanitized.index("{")
                end = sanitized.rindex("}") + 1
                data = json.loads(sanitized[start:end])
            except Exception:
                return None

        if data is None:
            return None
        if not isinstance(data, dict):
            return None

        return data

    def integrate_into_knowledge_base(
        self,
        analyzed_article: Dict[str, Any],
        article_metadata: Dict[str, Any],
        subject_blocks: List[Dict[str, Any]],
        stats: Dict[str, Any],
    ) -> None:
        relevant_subject_ids = analyzed_article.get("relevant_subject_ids") or []
        facts = analyzed_article.get("facts") or []
        actors = analyzed_article.get("actors") or []
        new_subject_name = analyzed_article.get("new_subject_name")
        new_subject_theme = analyzed_article.get("new_subject_theme")

        url = str(article_metadata.get("url") or "")
        source = str(article_metadata.get("source") or "")
        published = str(article_metadata.get("published") or "") or _now_iso()

        if not isinstance(relevant_subject_ids, list):
            relevant_subject_ids = []

        subjects_index: Dict[str, Dict[str, Any]] = {}
        for sb in subject_blocks:
            sid = str(
                sb.get("id")
                or sb.get("subject_id")
                or sb.get("subject_name")
                or sb.get("name")
                or ""
            )
            if sid:
                subjects_index[sid] = sb

        def _ensure_list(x: Any) -> List[Any]:
            if isinstance(x, list):
                return x
            return []

        facts_list: List[Dict[str, Any]] = []
        for f in _ensure_list(facts):
            if isinstance(f, dict):
                text = str(f.get("fact") or "").strip()
                impact = str(f.get("impact") or "neutral").strip()
            else:
                text = str(f).strip()
                impact = "neutral"
            if not text:
                continue
            facts_list.append({"fact": text, "impact": impact})

        if relevant_subject_ids and facts_list:
            for sid in relevant_subject_ids:
                sb = subjects_index.get(str(sid))
                if not sb:
                    continue
                consolidated = sb.get("consolidated_facts") or []
                if not isinstance(consolidated, list):
                    consolidated = []
                before_len = len(consolidated)
                for f in facts_list:
                    consolidated.append(
                        {
                            "fact": f["fact"],
                            "impact": f.get("impact", "neutral"),
                            "source": f"{source} — {url}",
                            "source_type": "web",
                            "review_number": None,
                            "published_date": published,
                        }
                    )
                    stats["facts_added"] += 1
                sb["consolidated_facts"] = consolidated

                # Merge actors
                existing_actors = sb.get("actors") or []
                if not isinstance(existing_actors, list):
                    existing_actors = []
                for a in _ensure_list(actors):
                    a_str = str(a).strip()
                    if a_str and a_str not in existing_actors:
                        existing_actors.append(a_str)
                sb["actors"] = existing_actors

                sb["last_updated"] = _now_iso()
                stats["subjects_enriched"].add(str(sb.get("id") or sid))

        # Optional creation of a brand new subject
        if (
            new_subject_name
            and isinstance(new_subject_name, str)
            and new_subject_name.strip()
            and new_subject_theme
            and isinstance(new_subject_theme, str)
            and len(facts_list) >= 2
        ):
            name = new_subject_name.strip()
            theme = new_subject_theme.strip()

            # Avoid duplicates if a subject with same name already exists
            for sb in subject_blocks:
                if str(sb.get("subject_name") or "").strip().lower() == name.lower():
                    break
            else:
                new_id = f"web_{int(time.time())}_{len(subject_blocks)+1}"
                new_block: Dict[str, Any] = {
                    "id": new_id,
                    "subject_name": name,
                    "theme": theme,
                    "trend": "growing",
                    "consolidated_facts": [],
                    "actors": list({_a.strip() for _a in _ensure_list(actors) if _a}),
                    "source_type": "web",
                    "created_from": "web_ingestion",
                    "created_at": _now_iso(),
                }
                for f in facts_list:
                    new_block["consolidated_facts"].append(
                        {
                            "fact": f["fact"],
                            "impact": f.get("impact", "neutral"),
                            "source": f"{source} — {url}",
                            "source_type": "web",
                            "review_number": None,
                            "published_date": published,
                        }
                    )
                    stats["facts_added"] += 1

                subject_blocks.append(new_block)
                stats["new_subjects_created"].append(name)
                console.print(
                    f"[yellow]+ New subject from web: {name}[/yellow]"
                )

    def run_daily_ingestion(
        self, subject_blocks: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        if subject_blocks is None:
            subject_blocks = _load_subject_blocks()

        if not isinstance(subject_blocks, list):
            subject_blocks = []

        stats: Dict[str, Any] = {
            "last_run": _now_iso(),
            "articles_fetched": 0,
            "articles_kept": 0,
            "articles_analyzed": 0,
            "facts_added": 0,
            "subjects_enriched": set(),
            "new_subjects_created": [],
            "sources": {
                "reuters": {"fetched": 0, "kept": 0, "analyzed": 0},
                "bloomberg": {"fetched": 0, "kept": 0, "analyzed": 0},
                "ft": {"fetched": 0, "kept": 0, "analyzed": 0},
            },
        }

        for skey in SOURCES.keys():
            raw_articles = fetch_rss_articles(skey)
            stats["sources"][skey]["fetched"] = len(raw_articles)
            stats["articles_fetched"] += len(raw_articles)

            relevant = filter_relevant_articles(raw_articles, subject_blocks)
            stats["sources"][skey]["kept"] = len(relevant)
            stats["articles_kept"] += len(relevant)

            for art in relevant:
                analyzed = self.analyze_article(art, subject_blocks)
                if not analyzed:
                    continue

                stats["sources"][skey]["analyzed"] += 1
                stats["articles_analyzed"] += 1

                self.integrate_into_knowledge_base(
                    analyzed_article=analyzed,
                    article_metadata=art,
                    subject_blocks=subject_blocks,
                    stats=stats,
                )

                time.sleep(0.5)

        # Persist KB and log
        _save_subject_blocks(subject_blocks)

        # Convert sets to lists for JSON
        stats["subjects_enriched"] = sorted(
            list(stats.get("subjects_enriched") or [])
        )

        WEB_INGESTION_LOG_PATH.write_text(
            json.dumps(stats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        console.print(
            "[green]✓ Web ingestion complete:\n"
            f"  {stats['facts_added']} facts added to {len(stats['subjects_enriched'])} subjects\n"
            f"  {len(stats['new_subjects_created'])} new subjects created[/green]"
        )

        return stats


def get_last_web_ingestion_stats() -> Optional[Dict[str, Any]]:
    if not WEB_INGESTION_LOG_PATH.is_file():
        return None
    try:
        data = json.loads(WEB_INGESTION_LOG_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        return None
    return None

