from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, List

import smtplib


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
KB_DIR = DATA_DIR / "knowledge_base"
KB_DIR.mkdir(parents=True, exist_ok=True)

ALERTS_PATH = KB_DIR / "sent_alerts.json"


def _load_env(name: str, default: str = "") -> str:
    return os.getenv(name, default)


ALERT_EMAIL_FROM = _load_env("ALERT_EMAIL_FROM")
ALERT_EMAIL_PASSWORD = _load_env("ALERT_EMAIL_PASSWORD")
ALERT_EMAIL_TO = _load_env("ALERT_EMAIL_TO")
ALERT_SMTP_HOST = _load_env("ALERT_SMTP_HOST", "smtp.gmail.com")
ALERT_SMTP_PORT = int(os.getenv("ALERT_SMTP_PORT", "587"))


class AlertManager:
    """
    Gestionnaire d'alertes email basées sur les divergences Polymarket.
    """

    def load_sent_alerts(self) -> List[Dict[str, Any]]:
        if not ALERTS_PATH.is_file():
            return []
        try:
            data = json.loads(ALERTS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return []
        if isinstance(data, list):
            return data
        return data.get("alerts") or []

    def _save_sent_alerts(self, alerts: List[Dict[str, Any]]) -> None:
        payload = {
            "last_updated": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "alerts": alerts,
        }
        ALERTS_PATH.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # ------------------------------------------------------------------
    # Règle d'envoi
    # ------------------------------------------------------------------
    def should_send_alert(
        self, spe_result: Dict[str, Any], sent_alerts: List[Dict[str, Any]]
    ) -> bool:
        tier = str(spe_result.get("opportunity_tier") or "").upper()
        # On ne prévient que pour les vraies opportunités (Tier A/B)
        if tier not in {"A", "B"}:
            return False

        if str(spe_result.get("recommended_position") or "SKIP").upper() == "SKIP":
            return False

        coverage_score = float(spe_result.get("coverage_score") or 0.0)
        # Couverture trop faible : on évite les alertes agressives
        if coverage_score <= 0.25:
            return False

        question = str(spe_result.get("market_question") or "").strip()
        if not question:
            return False

        now = datetime.utcnow()
        window_start = now - timedelta(hours=48)

        for a in sent_alerts:
            prev_q = str(a.get("market_question") or "").strip()
            if prev_q != question:
                continue
            ts = str(a.get("timestamp") or "")
            try:
                dt = datetime.fromisoformat(ts.replace("Z", ""))
            except Exception:
                continue
            if dt >= window_start:
                return False
        return True

    # ------------------------------------------------------------------
    # Formatage HTML (nouvelle structure d'analyse)
    # ------------------------------------------------------------------
    def format_email_html(self, spe_results: List[Dict[str, Any]]) -> str:
        n = len(spe_results)
        ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

        spe_results = sorted(
            spe_results,
            key=lambda a: (
                {"A": 0, "B": 1, "C": 2, "D": 3}.get(
                    str(a.get("opportunity_tier") or "D").upper(), 3
                ),
                -float(a.get("divergence_score") or 0.0),
            ),
        )

        n_a = sum(
            1
            for a in spe_results
            if str(a.get("opportunity_tier") or "").upper() == "A"
        )
        n_b = sum(
            1
            for a in spe_results
            if str(a.get("opportunity_tier") or "").upper() == "B"
        )

        cards_html = ""
        for a in spe_results:
            tier = str(a.get("opportunity_tier") or "").upper()
            rec = str(a.get("recommended_position") or "SKIP").upper()

            question = str(a.get("market_question") or "")
            end_date = ""  # La date de résolution est déjà dans la question
            market_prob = float(a.get("market_probability") or 0.0) * 100
            spe = float(a.get("spe") or 0.0) * 100
            score = float(a.get("divergence_score") or 0.0) * 100
            coverage_score = float(a.get("coverage_score") or 0.0)
            coverage_pct = coverage_score * 100

            spe_rationale = str(a.get("spe_rationale") or "")
            key_facts = a.get("key_facts_used") or []
            key_uncertainty = str(a.get("key_uncertainty") or "")
            resolution_signal = str(a.get("resolution_signal") or "")

            url = (
                f"https://polymarket.com/event/{a.get('market_id')}"
                if a.get("market_id")
                else "https://polymarket.com"
            )

            if tier == "A":
                tier_bg = "#ffd60a"
                border_color = "#ffd60a"
                tier_label = "TIER A"
            else:
                tier_bg = "#0a84ff"
                border_color = "#0a84ff"
                tier_label = "TIER B"

            if rec == "YES":
                rec_label = "PRENDRE POSITION: OUI"
                rec_bg = "#16a34a"
            elif rec == "NO":
                rec_label = "PRENDRE POSITION: NON"
                rec_bg = "#dc2626"
            else:
                rec_label = "NE PAS PRENDRE POSITION"
                rec_bg = "#4b5563"

            # Couleur de fiabilité basée sur la couverture
            if coverage_score > 0.7:
                coverage_color = "#e5e5e5"  # blanc
                coverage_label = "Couverture élevée — estimation fiable"
                spe_color = "#f9fafb"
                warning_html = ""
            elif coverage_score > 0.4:
                coverage_color = "#f97316"  # orange
                coverage_label = "Couverture moyenne — fiabilité modérée"
                spe_color = "#fed7aa"
                warning_html = ""
            else:
                coverage_color = "#9ca3af"  # gris
                coverage_label = "Couverture faible — estimation fragile"
                spe_color = "#e5e7eb"
                warning_html = (
                    f"<div style='font-size:12px;color:#facc15;margin-top:4px;'>"
                    f"⚠️ Couverture limitée ({coverage_pct:.0f}%) — estimation à prendre avec précaution."
                    f"</div>"
                )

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

            cards_html += f"""
            <div style="position:relative;background:#18181b;border-radius:12px;border-left:4px solid {border_color};padding:20px;margin-bottom:16px;border:1px solid #27272a;">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
                <div>
                  <span style="display:inline-block;padding:4px 10px;border-radius:999px;background:{tier_bg};color:#111114;font-size:11px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;">
                    {tier_label}
                  </span>
                </div>
                <div>
                  <span style="display:inline-block;padding:4px 10px;border-radius:999px;background:{rec_bg};color:#f9fafb;font-size:11px;font-weight:700;letter-spacing:0.05em;text-transform:uppercase;">
                    {rec_label}
                  </span>
                </div>
              </div>
              <div style="font-size:18px;font-weight:600;color:#e5e5e5;margin-bottom:4px;">{question}</div>
              <div style="font-size:12px;color:#a1a1aa;margin-bottom:14px;">
                Clôture : {end_date} • Volume : ${volume:,.0f}
              </div>
              <div style="display:flex;gap:16px;margin-bottom:10px;">
                <div style="flex:1;">
                  <div style="font-size:11px;color:#a1a1aa;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:4px;">SPE (Score de Probabilité Événementielle)</div>
                  <div style="font-size:20px;font-weight:600;color:{spe_color};margin-bottom:4px;">{spe:.1f}%</div>
                  <div style="width:100%;height:6px;border-radius:999px;background:#27272a;overflow:hidden;">
                    <div style="width:{min(max(spe,0),100):.1f}%;height:100%;background:linear-gradient(90deg,#22c55e,#a3e635);"></div>
                  </div>
                </div>
                <div style="flex:1;">
                  <div style="font-size:11px;color:#a1a1aa;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:4px;">Polymarket</div>
                  <div style="font-size:20px;font-weight:600;color:#e5e5e5;margin-bottom:4px;">{market_prob:.1f}%</div>
                  <div style="width:100%;height:6px;border-radius:999px;background:#27272a;overflow:hidden;">
                    <div style="width:{min(max(market_prob,0),100):.1f}%;height:100%;background:linear-gradient(90deg,#3b82f6,#38bdf8);"></div>
                  </div>
                </div>
              </div>
              <div style="font-size:13px;color:#e5e5e5;margin-bottom:12px;">
                <strong>Écart : {score:.1f} pts</strong>
              </div>
              <div style="font-size:12px;color:{coverage_color};margin-bottom:8px;">
                Couverture : {coverage_pct:.0f}% — {coverage_label}
              </div>
              {warning_html}
              <div style="font-size:13px;color:#e4e4e7;margin-bottom:6px;font-weight:600;">Notre analyse :</div>
              <div style="font-size:13px;color:#d4d4d8;margin-bottom:10px;line-height:1.5;">
                {spe_rationale}
              </div>
              <div style="font-size:13px;color:#e4e4e7;margin-bottom:6px;font-weight:600;">Faits clés :</div>
              <ul style="margin:0 0 12px 18px;padding:0;font-size:13px;color:#d4d4d8;list-style:disc;">
                {bullets_html}
              </ul>
              <div style="font-size:12px;color:#fb923c;margin-bottom:8px;">
                <strong>Incertitude principale :</strong> {key_uncertainty}
              </div>
              <div style="font-size:12px;color:#e5e5e5;margin-bottom:8px;">
                <strong>Signal de résolution :</strong> {resolution_signal}
              </div>
              <div style="font-size:12px;color:#a1a1aa;margin-bottom:12px;">
                Fiabilité de notre estimation : dépend directement de la couverture ci-dessus.
              </div>
              <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;font-size:12px;color:#a1a1aa;">
                <div></div>
                <a href="{url}" target="_blank" style="padding:8px 14px;border-radius:999px;background:#f97316;color:#111114;font-size:12px;font-weight:600;text-decoration:none;">
                  Voir sur Polymarket →
                </a>
              </div>
            </div>
            """

        # Explication SPE en pied de mail (ajoutée une seule fois par email)
        spe_footer = """
            <div style="margin-top:24px;font-size:11px;color:#a1a1aa;border-top:1px solid #27272a;padding-top:10px;line-height:1.5;">
              Le SPE (Score de Probabilité Événementielle) est calculé exclusivement à partir des faits accumulés
              dans nos revues d'actualité. Il est indépendant du score de confiance utilisé pour les hypothèses
              d'investissement.
            </div>
        """

        html = f"""
        <html>
          <body style="margin:0;padding:0;background:#09090b;color:#e5e5e5;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,Helvetica,Arial,sans-serif;">
            <div style="max-width:720px;margin:0 auto;padding:0 16px 32px;">
              <div style="background:#111114;border-radius:16px 16px 0 0;padding:32px 28px 24px 28px;border-bottom:1px solid #27272a;">
                <div style="font-size:11px;letter-spacing:0.18em;color:#71717a;text-transform:uppercase;margin-bottom:8px;">
                  Newsflow Analyst
                </div>
                <div style="font-size:24px;font-weight:650;color:#f4f4f5;margin-bottom:4px;">
                  Opportunités Polymarket
                </div>
                <div style="font-size:12px;color:#a1a1aa;">
                  {ts}
                </div>
              </div>
              <div style="background:#09090b;border-radius:0 0 16px 16px;padding:20px 24px 24px 24px;border:1px solid #27272a;border-top:none;">
                <div style="font-size:13px;color:#d4d4d8;margin-bottom:16px;line-height:1.5;">
                  {n} opportunité(s) Polymarket sélectionnées par l'outil — Tiers A : {n_a} | Tiers B : {n_b}.
                </div>
                {cards_html}
                {spe_footer}
                <div style="margin-top:24px;font-size:11px;color:#52525b;border-top:1px solid #27272a;padding-top:12px;text-align:center;">
                  Vous recevez cet email parce que les alertes Newsflow Analyst sont actives.<br/>
                  Pour désactiver les alertes, modifiez la configuration dans votre tableau de bord.
                </div>
              </div>
            </div>
          </body>
        </html>
        """
        return html

    # ------------------------------------------------------------------
    # Envoi
    # ------------------------------------------------------------------
    def send_alert(self, analyses: List[Dict[str, Any]]) -> bool:
        if not analyses:
            return False

        sent_alerts = self.load_sent_alerts()
        eligible = [a for a in analyses if self.should_send_alert(a, sent_alerts)]
        if not eligible:
            # Rien de nouveau à envoyer
            return False

        if not (ALERT_EMAIL_FROM and ALERT_EMAIL_PASSWORD and ALERT_EMAIL_TO):
            # Configuration incomplète
            return False

        # Filtre final : uniquement Tier A/B et position non SKIP
        eligible_final = [
            a
            for a in eligible
            if str(a.get("opportunity_tier") or "").upper() in {"A", "B"}
            and str(a.get("recommended_position") or "SKIP").upper() != "SKIP"
        ]
        if not eligible_final:
            return False

        html_body = self.format_email_html(eligible_final)
        n = len(eligible)
        n_a = sum(
            1
            for a in eligible_final
            if str(a.get("opportunity_tier") or "").upper() == "A"
        )
        n_b = sum(
            1
            for a in eligible_final
            if str(a.get("opportunity_tier") or "").upper() == "B"
        )
        subject = (
            "📡 Newsflow — "
            f"{n} opportunité(s) Polymarket | Tier A: {n_a} | Tier B: {n_b}"
        )

        msg = EmailMessage()
        msg["From"] = ALERT_EMAIL_FROM
        msg["To"] = ALERT_EMAIL_TO
        msg["Subject"] = subject
        msg.set_content("Votre client mail ne supporte pas le HTML.")
        msg.add_alternative(html_body, subtype="html")

        try:
            with smtplib.SMTP(ALERT_SMTP_HOST, ALERT_SMTP_PORT) as server:
                server.starttls()
                server.login(ALERT_EMAIL_FROM, ALERT_EMAIL_PASSWORD)
                server.send_message(msg)
        except Exception:
            return False

        now = datetime.utcnow().isoformat(timespec="seconds") + "Z"
        for a in eligible_final:
            record = {
                "timestamp": now,
                "market_question": a.get("market_question"),
                "opportunity_tier": a.get("opportunity_tier"),
                "email_to": ALERT_EMAIL_TO,
            }
            sent_alerts.append(record)

        self._save_sent_alerts(sent_alerts)
        return True

