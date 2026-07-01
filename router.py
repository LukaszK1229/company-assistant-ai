import os

from typing import Literal
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

openai_client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
)



Route = Literal["HR", "FINANCE", "IT", "REQUEST", "FALLBACK", "UNCERTAIN"]


HR_KEYWORDS = [
    "vacation",
    "leave",
    "sick leave",
    "employee document",
    "employment certificate",
    "certificate",
    "recruitment",
    "onboarding",
    "hr portal",
    "hr policy",
]

FINANCE_KEYWORDS = [
    "invoice",
    "payment",
    "expense",
    "reimbursement",
    "business trip",
    "travel",
    "budget",
    "procurement",
    "purchase order",
    "vendor",
]

IT_KEYWORDS = [
    "vpn",
    "password",
    "mfa",
    "email",
    "laptop",
    "printer",
    "software",
    "jira",
    "salesforce",
    "hardware",
    "access",
]


REQUEST_KEYWORDS = [
    "not working",
    "i need access",
    "lost access",
    "cannot access",
    "can't access",
    "broken",
    "issue",
    "problem",
    "request",
    "help me",
]


def deterministic_filter(question: str) -> Route:
    question_lower = question.lower()

    if any(keyword in question_lower for keyword in REQUEST_KEYWORDS):
        return "REQUEST"
    if any(keyword in question_lower for keyword in HR_KEYWORDS):
        return "HR"
    if any(keyword in question_lower for keyword in FINANCE_KEYWORDS):
        return "FINANCE"
    if any(keyword in question_lower for keyword in IT_KEYWORDS):
        return "IT"
    

    return "UNCERTAIN"



def small_model_router(question: str) -> Route:
    response = openai_client.chat.completions.create(
        model="openai/gpt-4.1-nano",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": """
You are a routing classifier.

Classify the user question into exactly one category:

HR
FINANCE
IT
REQUEST
FALLBACK

Rules:

HR:
- vacation
- leave
- sick leave
- onboarding
- recruitment
- employee documents
- certificates

FINANCE:
- invoices
- payments
- reimbursements
- expense reports
- budgets
- procurement
- business trips

IT:
- VPN
- MFA
- password
- software installation
- laptop
- printer
- Jira
- Salesforce
- email systems

REQUEST:
- access requests
- account creation
- permission requests
- service requests
- issue reporting
- incident reporting

FALLBACK:
- everything else

Return only one word:
HR
FINANCE
IT
REQUEST
FALLBACK
                """,
            },
            {
                "role": "user",
                "content": question,
            },
        ],
    )

    route = response.choices[0].message.content.strip().upper()

    allowed_routes = {
        "HR",
        "FINANCE",
        "IT",
        "REQUEST",
        "FALLBACK",
    }

    if route not in allowed_routes:
        return "FALLBACK"

    return route



def route_question(question: str) -> Route:
    route = deterministic_filter(question)

    if route != "UNCERTAIN":
        return route
    
    return small_model_router(question)