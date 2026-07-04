# src/alerts.py
# ─────────────────────────────────────────────────────
# Email Alert System
# Sends automatic alerts for:
#   1. Critical restock urgency
#   2. Forecast revenue drop warning
#   3. Daily summary report
#
# Uses Gmail SMTP (App Password required)
# Setup guide:
#   1. Go to https://myaccount.google.com/apppasswords
#   2. Create an App Password for "Mail"
#   3. Use that 16-char password as ALERT_PASSWORD
#   (Do NOT use your main Gmail password)
# ─────────────────────────────────────────────────────

import smtplib
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
import pandas as pd


# ── Config — set via environment variables ────────────
SMTP_HOST    = "smtp.gmail.com"
SMTP_PORT    = 587
SENDER_EMAIL = os.getenv("ALERT_EMAIL", "")
SENDER_PASS  = os.getenv("ALERT_PASSWORD", "")
RECIPIENT    = os.getenv("ALERT_RECIPIENT", "")


def configure_alerts(sender_email: str, app_password: str, recipient: str):
    """Set credentials at runtime (alternative to env vars)."""
    global SENDER_EMAIL, SENDER_PASS, RECIPIENT
    SENDER_EMAIL = sender_email
    SENDER_PASS  = app_password
    RECIPIENT    = recipient
    print(f"[ALERT] Configured: {sender_email} -> {recipient}")


def _send_email(subject: str, html_body: str, recipient: str = None) -> bool:
    """Core sender — TLS over port 587."""
    to = recipient or RECIPIENT
    if not all([SENDER_EMAIL, SENDER_PASS, to]):
        print("[ALERT] Email credentials not configured.")
        print("        Set ALERT_EMAIL, ALERT_PASSWORD, ALERT_RECIPIENT env vars")
        print("        or call configure_alerts() before running alerts.")
        return False

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = SENDER_EMAIL
    msg["To"]      = to
    msg.attach(MIMEText(html_body, "html"))

    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
            server.ehlo()
            server.starttls()
            server.login(SENDER_EMAIL, SENDER_PASS)
            server.sendmail(SENDER_EMAIL, to, msg.as_string())
        print(f"[ALERT] Sent -> {to} | {subject}")
        return True
    except smtplib.SMTPAuthenticationError:
        print("[ALERT] Auth failed. Check your Gmail App Password.")
        return False
    except Exception as e:
        print(f"[ALERT] Failed: {e}")
        return False


# ── Alert 1: Critical restock ─────────────────────────

def send_restock_alert(restock_report: pd.DataFrame, recipient: str = None):
    """Send email if Critical or High priority products need restocking."""
    if restock_report is None or restock_report.empty:
        return

    urgent = restock_report[restock_report['priority_level'].isin(['Critical', 'High'])]
    if urgent.empty:
        print("[ALERT] No critical restock items — no email sent.")
        return

    rows_html = ""
    for _, row in urgent.head(10).iterrows():
        badge_color = '#c0392b' if row['priority_level'] == 'Critical' else '#e67e22'
        rows_html += f"""
        <tr>
          <td style="padding:8px;border-bottom:1px solid #eee;">{row['description'][:40]}</td>
          <td style="padding:8px;border-bottom:1px solid #eee;text-align:center;">
            <span style="background:{badge_color};color:#fff;padding:3px 8px;
                         border-radius:4px;font-size:12px;">{row['priority_level']}</span>
          </td>
          <td style="padding:8px;border-bottom:1px solid #eee;text-align:right;">
            {row['suggested_units']}
          </td>
          <td style="padding:8px;border-bottom:1px solid #eee;text-align:right;">
            £{float(row['estimated_restock_cost']):,.2f}
          </td>
          <td style="padding:8px;border-bottom:1px solid #eee;">{row['trend_label']}</td>
        </tr>"""

    n_critical = int((urgent['priority_level'] == 'Critical').sum())
    n_high     = int((urgent['priority_level'] == 'High').sum())

    html = f"""
    <html><body style="font-family:Arial,sans-serif;max-width:700px;margin:auto;">
      <div style="background:#c0392b;color:#fff;padding:20px;border-radius:8px 8px 0 0;">
        <h2 style="margin:0;">Restock Alert — Action Required</h2>
        <p style="margin:5px 0 0;">{datetime.now().strftime('%A, %d %B %Y at %H:%M')}</p>
      </div>
      <div style="background:#fff;padding:20px;border:1px solid #ddd;border-top:none;">
        <p style="font-size:16px;">
          Your retail system has flagged <strong>{n_critical} Critical</strong> and
          <strong>{n_high} High</strong> priority products that need restocking urgently.
        </p>
        <table width="100%" cellpadding="0" cellspacing="0"
               style="border-collapse:collapse;margin-top:15px;">
          <thead>
            <tr style="background:#f5f5f5;">
              <th style="padding:10px;text-align:left;">Product</th>
              <th style="padding:10px;">Priority</th>
              <th style="padding:10px;text-align:right;">Qty</th>
              <th style="padding:10px;text-align:right;">Est. Cost</th>
              <th style="padding:10px;text-align:left;">Trend</th>
            </tr>
          </thead>
          <tbody>{rows_html}</tbody>
        </table>
        <p style="margin-top:20px;color:#555;font-size:13px;">
          Place orders within 24-48 hours to avoid stockouts.
          Full report: outputs/restock_recommendations.csv
        </p>
      </div>
      <div style="background:#f9f9f9;padding:12px;border:1px solid #ddd;border-top:none;
                  border-radius:0 0 8px 8px;text-align:center;color:#999;font-size:12px;">
        Retail AI Dashboard — Automated Alert
      </div>
    </body></html>"""

    subject = f"Restock Alert: {n_critical} Critical, {n_high} High Priority Products"
    _send_email(subject, html, recipient)


# ── Alert 2: Forecast drop warning ───────────────────

def send_forecast_alert(forecast_df: pd.DataFrame,
                         historical_avg: float,
                         recipient: str = None):
    """Send email if next 7-day forecast is >20% below historical average."""
    if forecast_df is None or forecast_df.empty:
        return

    rev_col = 'ensemble' if 'ensemble' in forecast_df.columns else 'predicted_revenue'
    next7   = forecast_df.head(7)[rev_col].sum()
    next30  = forecast_df.head(30)[rev_col].sum()
    exp7    = historical_avg * 7
    pct     = ((next7 - exp7) / exp7 * 100) if exp7 > 0 else 0

    if pct > -20:
        print(f"[ALERT] Forecast normal ({pct:+.1f}% vs avg) — no alert sent.")
        return

    severity    = "Critical" if pct < -35 else "Warning"
    badge_color = '#c0392b'  if pct < -35 else '#e67e22'

    html = f"""
    <html><body style="font-family:Arial,sans-serif;max-width:700px;margin:auto;">
      <div style="background:{badge_color};color:#fff;padding:20px;border-radius:8px 8px 0 0;">
        <h2 style="margin:0;">Forecast Revenue Drop — {severity}</h2>
        <p style="margin:5px 0 0;">{datetime.now().strftime('%A, %d %B %Y at %H:%M')}</p>
      </div>
      <div style="background:#fff;padding:20px;border:1px solid #ddd;border-top:none;">
        <p style="font-size:16px;">
          The ensemble forecast predicts a
          <strong style="color:{badge_color};">{abs(pct):.0f}% drop</strong>
          in revenue over the next 7 days vs. historical average.
        </p>
        <table width="100%" style="border-collapse:collapse;margin:15px 0;">
          <tr style="background:#f5f5f5;">
            <td style="padding:12px;font-weight:bold;">Next 7-Day Forecast</td>
            <td style="padding:12px;text-align:right;font-size:20px;color:{badge_color};">
              £{next7:,.0f}</td>
          </tr>
          <tr>
            <td style="padding:12px;">Historical 7-Day Average</td>
            <td style="padding:12px;text-align:right;">£{exp7:,.0f}</td>
          </tr>
          <tr style="background:#fff3cd;">
            <td style="padding:12px;font-weight:bold;">Difference</td>
            <td style="padding:12px;text-align:right;font-weight:bold;color:{badge_color};">
              {pct:+.1f}%</td>
          </tr>
          <tr>
            <td style="padding:12px;">Next 30-Day Forecast</td>
            <td style="padding:12px;text-align:right;">£{next30:,.0f}</td>
          </tr>
        </table>
        <p style="color:#555;font-size:14px;"><strong>Suggested actions:</strong></p>
        <ul style="color:#555;font-size:14px;line-height:1.8;">
          <li>Review active promotions — consider a flash sale</li>
          <li>Check for supply chain disruptions</li>
          <li>Re-engage at-risk customers with targeted campaigns</li>
          <li>Check anomaly detection report for recent drops</li>
        </ul>
      </div>
      <div style="background:#f9f9f9;padding:12px;border:1px solid #ddd;border-top:none;
                  border-radius:0 0 8px 8px;text-align:center;color:#999;font-size:12px;">
        Retail AI Dashboard — Automated Alert
      </div>
    </body></html>"""

    subject = f"Forecast Alert: Revenue {pct:+.0f}% vs Average Next Week"
    _send_email(subject, html, recipient)


# ── Alert 3: Daily summary report ────────────────────

def send_daily_summary(df: pd.DataFrame,
                        restock_report: pd.DataFrame = None,
                        forecast_df: pd.DataFrame = None,
                        decisions_df: pd.DataFrame = None,
                        recipient: str = None):
    """Send a full daily briefing: KPIs, top products, forecast, action items."""
    today     = df['invoice_date'].max()
    yesterday = today - pd.Timedelta(days=1)
    last7     = today - pd.Timedelta(days=7)

    yday   = df[df['invoice_date'].dt.date == yesterday.date()]
    week   = df[df['invoice_date'] >= last7]
    rev_y  = yday['total_sales'].sum()
    rev_w  = week['total_sales'].sum()
    ord_y  = yday['invoice_no'].nunique()
    cust_y = yday['customer_id'].nunique()

    if not yday.empty:
        top3 = (yday.groupby('description')['total_sales'].sum()
                    .sort_values(ascending=False).head(3))
        top3_html = "".join(
            f"<li><strong>{p[:35]}</strong> — £{v:,.0f}</li>"
            for p, v in top3.items()
        )
    else:
        top3_html = "<li>No transaction data for yesterday</li>"

    if forecast_df is not None and not forecast_df.empty:
        rev_col   = 'ensemble' if 'ensemble' in forecast_df.columns else 'predicted_revenue'
        next7_rev = forecast_df.head(7)[rev_col].sum()
        forecast_blurb = f"Next 7-day ensemble forecast: <strong>£{next7_rev:,.0f}</strong>"
    else:
        forecast_blurb = "Forecast not available."

    if decisions_df is not None and not decisions_df.empty:
        actions_html = ""
        for _, row in decisions_df.head(5).iterrows():
            icon  = row.get('icon', '')
            pri   = row.get('priority', '')
            act   = row.get('action', '')
            color = '#c0392b' if pri == 'Critical' else '#e67e22' if pri == 'High' else '#2980b9'
            actions_html += f"""
            <tr>
              <td style="padding:8px;border-bottom:1px solid #eee;width:30px;">{icon}</td>
              <td style="padding:8px;border-bottom:1px solid #eee;">
                <span style="color:{color};font-weight:bold;">[{pri}]</span> {act}
              </td>
            </tr>"""
    else:
        actions_html = "<tr><td colspan='2' style='padding:8px;'>No critical actions today.</td></tr>"

    html = f"""
    <html><body style="font-family:Arial,sans-serif;max-width:700px;margin:auto;">
      <div style="background:#2c3e50;color:#fff;padding:20px;border-radius:8px 8px 0 0;">
        <h2 style="margin:0;">Daily Retail Intelligence Report</h2>
        <p style="margin:5px 0 0;">{today.strftime('%A, %d %B %Y')}</p>
      </div>
      <div style="background:#fff;padding:20px;border:1px solid #ddd;border-top:none;">

        <h3 style="color:#2c3e50;border-bottom:2px solid #eee;padding-bottom:8px;">
          Yesterday's Performance
        </h3>
        <table width="100%" style="border-collapse:collapse;margin-bottom:10px;">
          <tr>
            <td style="padding:12px;background:#f8f9fa;border-radius:6px;text-align:center;width:24%;">
              <div style="font-size:22px;font-weight:bold;color:#2c3e50;">£{rev_y:,.0f}</div>
              <div style="font-size:12px;color:#666;">Revenue</div>
            </td>
            <td width="2%"></td>
            <td style="padding:12px;background:#f8f9fa;border-radius:6px;text-align:center;width:24%;">
              <div style="font-size:22px;font-weight:bold;color:#2c3e50;">{ord_y}</div>
              <div style="font-size:12px;color:#666;">Orders</div>
            </td>
            <td width="2%"></td>
            <td style="padding:12px;background:#f8f9fa;border-radius:6px;text-align:center;width:24%;">
              <div style="font-size:22px;font-weight:bold;color:#2c3e50;">{cust_y}</div>
              <div style="font-size:12px;color:#666;">Customers</div>
            </td>
            <td width="2%"></td>
            <td style="padding:12px;background:#f8f9fa;border-radius:6px;text-align:center;width:24%;">
              <div style="font-size:22px;font-weight:bold;color:#2c3e50;">£{rev_w:,.0f}</div>
              <div style="font-size:12px;color:#666;">Last 7 Days</div>
            </td>
          </tr>
        </table>

        <h3 style="color:#2c3e50;border-bottom:2px solid #eee;padding-bottom:8px;margin-top:20px;">
          Top Products Yesterday
        </h3>
        <ul style="line-height:2.0;color:#333;">{top3_html}</ul>

        <h3 style="color:#2c3e50;border-bottom:2px solid #eee;padding-bottom:8px;margin-top:20px;">
          Forecast Snapshot
        </h3>
        <p style="font-size:15px;color:#333;">{forecast_blurb}</p>

        <h3 style="color:#2c3e50;border-bottom:2px solid #eee;padding-bottom:8px;margin-top:20px;">
          Today's Action Items
        </h3>
        <table width="100%" style="border-collapse:collapse;">{actions_html}</table>
      </div>
      <div style="background:#f9f9f9;padding:12px;border:1px solid #ddd;border-top:none;
                  border-radius:0 0 8px 8px;text-align:center;color:#999;font-size:12px;">
        Retail AI Dashboard — Daily Automated Report
      </div>
    </body></html>"""

    subject = f"Daily Report — {today.strftime('%d %b %Y')} | Revenue £{rev_y:,.0f}"
    _send_email(subject, html, recipient)


# ── Run all alerts at once ────────────────────────────

def run_all_alerts(df: pd.DataFrame,
                   restock_report: pd.DataFrame = None,
                   forecast_df: pd.DataFrame = None,
                   decisions_df: pd.DataFrame = None,
                   recipient: str = None):
    """
    Call this once after the full pipeline completes.
    Sends only the alerts that are relevant — won't spam you if nothing is wrong.
    """
    print("\n[ALERT] Running alert checks...")
    historical_avg = df.resample('D', on='invoice_date')['total_sales'].sum().mean()

    send_restock_alert(restock_report, recipient)
    send_forecast_alert(forecast_df, historical_avg, recipient)
    send_daily_summary(df, restock_report, forecast_df, decisions_df, recipient)
    print("[ALERT] All checks complete.")
