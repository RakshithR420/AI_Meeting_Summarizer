from email_tools import EmailTool
from model.summarize import final_summary, extract_action_items
from config import EMAILS


def email_action_items():
    action_items = extract_action_items(final_summary)
    email_tool = EmailTool()
    for name, tasks in action_items.items():
        body = f"Hi {name.title()},\n\nYou have the following action items from the meeting:\n"
        for item in tasks:
            body += f"- {item}\n"
        body += "\nRegards,\nYour Team"
        email_tool.send(name, body)

if __name__ == "__main__":
    email_action_items()
