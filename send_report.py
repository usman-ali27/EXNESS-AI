"""Send the generated performance HTML report via SMTP.

Environment variables expected:
- SMTP_SERVER (e.g., smtp.gmail.com)
- SMTP_PORT (e.g., 465 for SSL or 587 for STARTTLS)
- SMTP_USER
- SMTP_PASS
- REPORT_TO (comma-separated recipient emails)

Usage:
    python send_report.py

This script attaches `logs/perf_report.html` as the email body and embeds `logs/perf.png`.
"""
import os
import smtplib
from datetime import datetime
from email.message import EmailMessage
from email.utils import make_msgid
from pathlib import Path

REPORT_HTML = Path('logs') / 'perf_report.html'
REPORT_PNG = Path('logs') / 'perf.png'


def send_report():
    smtp_server = os.getenv('SMTP_SERVER')
    smtp_port = int(os.getenv('SMTP_PORT', '0') or 0)
    smtp_user = os.getenv('SMTP_USER')
    smtp_pass = os.getenv('SMTP_PASS')
    recipients = os.getenv('REPORT_TO')

    if not smtp_server or not smtp_port or not smtp_user or not smtp_pass or not recipients:
        print('Missing SMTP configuration in environment. Please set SMTP_SERVER, SMTP_PORT, SMTP_USER, SMTP_PASS, REPORT_TO')
        return False

    recipients = [r.strip() for r in recipients.split(',') if r.strip()]
    if not recipients:
        print('No recipients provided in REPORT_TO')
        return False

    if not REPORT_HTML.exists():
        print(f'Report HTML not found at {REPORT_HTML}. Generate it first.')
        return False

    html_body = REPORT_HTML.read_text(encoding='utf-8')

    msg = EmailMessage()
    msg['Subject'] = 'AI-EXNESS Performance Report'
    msg['From'] = smtp_user
    msg['To'] = ', '.join(recipients)

    # Embed image if present
    if REPORT_PNG.exists():
        cid = make_msgid(domain='example.com')
        # Replace image source if report uses relative path
        # We'll attach the image and reference it by CID in the HTML body
        html_with_img = html_body.replace( str(REPORT_PNG), f'cid:{cid[1:-1]}' )
        msg.set_content('Performance report attached as HTML/html')
        msg.add_alternative(html_with_img, subtype='html')

        with open(REPORT_PNG, 'rb') as img:
            msg.get_payload()[1].add_related(img.read(), maintype='image', subtype='png', cid=cid)
    else:
        msg.set_content('Performance report attached as HTML')
        msg.add_alternative(html_body, subtype='html')

    # Send email (SSL if port 465, else try STARTTLS)
    try:
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_server, smtp_port) as server:
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
        else:
            with smtplib.SMTP(smtp_server, smtp_port) as server:
                server.ehlo()
                server.starttls()
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
        _log_email_attempt(recipients, True, '')
        print('Report emailed to:', recipients)
        return True
    except Exception as e:
        _log_email_attempt(recipients, False, str(e))
        print('Failed to send report:', e)
        return False


def _log_email_attempt(recipients, success: bool, message: str):
    try:
        os.makedirs('logs', exist_ok=True)
        with open('logs/email.log', 'a', encoding='utf-8') as f:
            f.write(f"{datetime.utcnow().isoformat()}Z\t{','.join(recipients)}\t{'OK' if success else 'FAIL'}\t{message}\n")
    except Exception:
        pass


if __name__ == '__main__':
    send_report()
