from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class InvestmentHypothesis:
    id: str
    created_date: str
    last_updated: str
    theme: str
    hypothesis: str
    confidence_score: float
    confidence_label: str
    supporting_signals: List[Any]
    counter_signals: List[Any]
    status: str  # "active" | "weakened" | "confirmed"


class KnowledgeStore:
    """
    Gestion de la base de connaissances persistante sous forme de JSON.

    Deux fichiers sont maintenus dans `data/knowledge_base/` :
      - `reviews_history.json` : liste de toutes les analyses passées
      - `hypotheses.json` : liste des hypothèses d'investissement
    """

    def __init__(self, base_data_dir: str | os.PathLike | None = None) -> None:
        if base_data_dir is None:
            self.base_data_dir = Path(__file__).resolve().parents[1] / "data"
        else:
            self.base_data_dir = Path(base_data_dir)

        self.kb_dir = self.base_data_dir / "knowledge_base"
        self.kb_dir.mkdir(parents=True, exist_ok=True)

        self.reviews_path = self.kb_dir / "reviews_history.json"
        self.hypotheses_path = self.kb_dir / "hypotheses.json"

        # S'assurer que les fichiers existent et contiennent au minimum une liste vide
        self._ensure_file(self.reviews_path)
        self._ensure_file(self.hypotheses_path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _ensure_file(self, path: Path) -> None:
        if not path.exists():
            path.write_text("[]", encoding="utf-8")
            return

        # Si le fichier existe mais est vide / illisible, on le remet à une liste vide
        try:
            content = path.read_text(encoding="utf-8").strip()
            if not content:
                path.write_text("[]", encoding="utf-8")
        except Exception:
            path.write_text("[]", encoding="utf-8")

    def _read_json_list(self, path: Path) -> List[Any]:
        self._ensure_file(path)
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError:
            data = []
        if not isinstance(data, list):
            data = []
        return data

    def _write_json_list(self, path: Path, items: List[Any]) -> None:
        # Toujours lire avant d'écrire pour respecter la consigne,
        # même si on n'utilise pas forcément le contenu (déjà lu ailleurs).
        _ = self._read_json_list(path)
        with path.open("w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # Reviews
    # ------------------------------------------------------------------
    def add_review(self, analysis: Dict[str, Any]) -> bool:
        """
        Ajoute une analyse au fichier `reviews_history.json` si elle n'existe pas déjà.
        Retourne True si l'analyse a été ajoutée, False si un enregistrement avec le même
        filename existait déjà (insertion ignorée).
        """
        reviews = self._read_json_list(self.reviews_path)
        filename = str(analysis.get("filename", "") or "")

        # Chercher si une review avec ce filename existe déjà
        existing_index: int | None = None
        existing_review_number: int | None = None
        for idx, r in enumerate(reviews):
            if not isinstance(r, dict):
                continue
            if (r.get("filename") or "") == filename:
                existing_index = idx
                try:
                    existing_review_number = int(
                        (r.get("review_number") or 0)  # type: ignore[arg-type]
                    )
                except Exception:
                    existing_review_number = None
                break

        # (Ré)attribuer le review_number : on conserve celui déjà présent
        # s'il existe, sinon on le déduit du nom de fichier.
        review_number = (
            existing_review_number
            if existing_review_number is not None
            else self._extract_review_number(filename)
        )
        analysis = {
            **analysis,
            "review_number": review_number,
        }

        if existing_index is not None:
            # Mise à jour en place de l'entrée existante (upsert)
            reviews[existing_index] = analysis
        else:
            # Nouvelle entrée
            reviews.append(analysis)
        reviews_sorted = sorted(
            reviews,
            key=lambda r: int(
                (r.get("review_number") if isinstance(r, dict) else 0) or 0
            ),
        )
        self._write_json_list(self.reviews_path, reviews_sorted)

        # True si nouvelle entrée, False si mise à jour d'une entrée existante
        return existing_index is None

    def get_all_reviews(self) -> List[Dict[str, Any]]:
        """
        Retourne la liste complète des analyses.
        """
        reviews = self._read_json_list(self.reviews_path)

        # S'assurer que chaque entrée possède un review_number cohérent.
        for review in reviews:
            if not isinstance(review, Dict):
                continue
            if "review_number" not in review:
                filename = str(review.get("filename", "") or "")
                review["review_number"] = self._extract_review_number(filename)

        reviews_sorted = sorted(
            reviews,
            key=lambda r: int(
                (r.get("review_number") if isinstance(r, dict) else 0) or 0
            ),
        )
        return reviews_sorted

    def _extract_review_number(self, filename: str) -> int:
        """
        Extrait le numéro de revue à partir du nom de fichier (ex: 'Octogone 69.pdf').
        Utilise la première séquence de chiffres trouvée, ou 0 si rien.
        """
        match = re.search(r"\d+", filename)
        if not match:
            return 0
        try:
            return int(match.group(0))
        except ValueError:
            return 0

    def get_reviews_by_theme(self, theme: str) -> List[Dict[str, Any]]:
        """
        Retourne les analyses qui contiennent le thème donné.
        """
        theme_reviews: List[Dict[str, Any]] = []
        all_reviews = self._read_json_list(self.reviews_path)

        for review in all_reviews:
            themes = review.get("themes", {})
            if not isinstance(themes, dict):
                continue
            if theme in themes:
                theme_reviews.append(review)

        return theme_reviews

    # ------------------------------------------------------------------
    # Hypotheses
    # ------------------------------------------------------------------
    def _now_iso(self) -> str:
        return datetime.utcnow().isoformat(timespec="seconds") + "Z"

    def _generate_hypothesis_id(self, theme: str) -> str:
        # Identifiant simple basé sur le temps + thème
        ts = datetime.utcnow().strftime("%Y%m%d%H%M%S")
        safe_theme = "".join(c for c in theme if c.isalnum() or c in ("-", "_"))[:30]
        return f"{safe_theme or 'hyp'}_{ts}"

    def save_hypothesis(self, hypothesis: Dict[str, Any]) -> str:
        """
        Ajoute une nouvelle hypothèse d'investissement dans `hypotheses.json`.

        Si aucun `id` n'est fourni, il est généré automatiquement.
        """
        hypotheses = self._read_json_list(self.hypotheses_path)

        theme = str(hypothesis.get("theme", "") or "").strip()
        hyp_text = str(hypothesis.get("hypothesis", "") or "").strip()
        confidence = float(hypothesis.get("confidence_score", 0.0) or 0.0)
        # Calcul simple au cas où le label n'a pas déjà été fourni
        if "confidence_label" in hypothesis:
            confidence_label = str(hypothesis.get("confidence_label") or "")
        else:
            if confidence < 0.25:
                confidence_label = "Faible"
            elif confidence < 0.40:
                confidence_label = "Spéculatif"
            elif confidence < 0.55:
                confidence_label = "Modéré"
            elif confidence < 0.70:
                confidence_label = "Solide"
            elif confidence < 0.85:
                confidence_label = "Fort"
            else:
                confidence_label = "Très fort"
        supporting = hypothesis.get("supporting_signals") or []
        counter = hypothesis.get("counter_signals") or []
        status = str(hypothesis.get("status") or "active")

        created = self._now_iso()
        hyp_id = str(hypothesis.get("id") or self._generate_hypothesis_id(theme))

        hyp = InvestmentHypothesis(
            id=hyp_id,
            created_date=created,
            last_updated=created,
            theme=theme,
            hypothesis=hyp_text,
            confidence_score=confidence,
            confidence_label=confidence_label,
            # On conserve la structure telle quelle (dicts avec signal/source),
            # sans les convertir en chaînes, pour un rendu propre dans le dashboard.
            supporting_signals=supporting,
            counter_signals=counter,
            status=status,
        )

        hypotheses.append(asdict(hyp))
        self._write_json_list(self.hypotheses_path, hypotheses)

        return hyp_id

    def get_hypotheses(self) -> List[Dict[str, Any]]:
        """
        Retourne la liste de toutes les hypothèses.
        """
        raw_list = self._read_json_list(self.hypotheses_path)

        # Migration douce : si certains signaux ont été sauvegardés comme
        # chaînes "{'signal': ..., 'source': ...}", on les reconvertit en dict.
        import ast

        for hyp in raw_list:
            if not isinstance(hyp, dict):
                continue
            for field in ("supporting_signals", "counter_signals"):
                items = hyp.get(field) or []
                if not isinstance(items, list):
                    continue
                cleaned: List[Any] = []
                for it in items:
                    if isinstance(it, dict):
                        cleaned.append(it)
                    elif isinstance(it, str):
                        txt = it.strip()
                        if txt.startswith("{") and txt.endswith("}"):
                            try:
                                parsed = ast.literal_eval(txt)
                                if isinstance(parsed, dict):
                                    cleaned.append(parsed)
                                    continue
                            except Exception:
                                pass
                        cleaned.append(txt)
                    else:
                        cleaned.append(it)
                hyp[field] = cleaned

        return raw_list

    def update_hypothesis_status(
        self,
        hypothesis_id: str,
        new_signals: List[str],
        counter_signals: List[str],
    ) -> None:
        """
        Met à jour une hypothèse en ajoutant de nouveaux signaux
        de soutien / de contre-tendance et en ajustant éventuellement
        son statut.

        Règle simple pour le statut:
          - uniquement des `counter_signals` -> "weakened"
          - uniquement des `new_signals` -> "confirmed"
          - les deux présents -> statut inchangé
        """
        hypotheses = self._read_json_list(self.hypotheses_path)
        updated = False

        for hyp in hypotheses:
            if hyp.get("id") != hypothesis_id:
                continue

            supp = hyp.get("supporting_signals") or []
            if not isinstance(supp, list):
                supp = []
            coun = hyp.get("counter_signals") or []
            if not isinstance(coun, list):
                coun = []

            # Ajout avec déduplication simple
            for s in new_signals or []:
                s = str(s).strip()
                if s and s not in supp:
                    supp.append(s)
            for s in counter_signals or []:
                s = str(s).strip()
                if s and s not in coun:
                    coun.append(s)

            hyp["supporting_signals"] = supp
            hyp["counter_signals"] = coun
            hyp["last_updated"] = self._now_iso()

            has_new = bool(new_signals)
            has_counter = bool(counter_signals)
            current_status = hyp.get("status", "active")

            if has_counter and not has_new:
                hyp["status"] = "weakened"
            elif has_new and not has_counter:
                hyp["status"] = "confirmed"
            else:
                hyp["status"] = current_status

            updated = True
            break

        if updated:
            self._write_json_list(self.hypotheses_path, hypotheses)

