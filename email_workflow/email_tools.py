import smtplib
from email.mime.text import MIMEText
from .config import SMTP_SERVER, FROM_EMAIL, EMAIL_PASSWORD, EMAILS

# Use default SMTP port 587 if not set in config
try:
    from .config import SMTP_PORT
except ImportError:
    SMTP_PORT = 587


class EmailTool:
    def send(self, name: str, body: str, subject: str = "Action Item Assigned"):
        to_email = EMAILS.get(name)
        if not to_email:
            raise ValueError(f"No email found for {name}")
        msg = MIMEText(body)
        msg['Subject'] = subject
        msg['From'] = FROM_EMAIL
        msg['To'] = to_email
        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
            server.starttls()
            server.login(FROM_EMAIL, EMAIL_PASSWORD)
            server.send_message(msg)
        return f"Email sent to {to_email}"
