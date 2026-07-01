import os
import json


from openai import OpenAI
from dotenv import load_dotenv
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from router import route_question
from retriever import hr_retriever, finance_retriever, it_retriever
from ticket_tool import create_ticket

load_dotenv()


OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")


openai_client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
)




class AssistantState(TypedDict):
    question: str
    route: str
    answer: str
    retrieved_context: list
    sources: list
    tool_used: str
    classification: dict
    ticket: dict




def router_node(state: AssistantState) -> AssistantState:
    route = route_question(state["question"])

    return {
         **state,
         "route": route,
      }

def route_after_router(state: AssistantState) -> AssistantState:
    return state["route"]

def hr_node(state: AssistantState) -> AssistantState:
    context = hr_retriever(state["question"])

    return {
        **state,
        "retrieved_context": context,
        "tool_used": "hr_retriever",
    }



def finance_node(state: AssistantState) -> AssistantState:
    context = finance_retriever(state["question"])

    return {
        **state,
        "retrieved_context": context,
        "tool_used": "finance_retriever",
    }


def it_node(state: AssistantState) -> AssistantState:
    context = it_retriever(state["question"])

    return {
        **state,
        "retrieved_context": context,
        "tool_used": "it_retriever",
    }

def request_node(state: AssistantState) -> AssistantState:
    response = openai_client.chat.completions.create(
        model="openai/gpt-4.1-nano",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": """
You are a company request classifier.


Classify the user request into structured JSON.

Allowed categories:
IT_ACCESS
IT_INCIDENT
IT_HARDWARE
IT_SOFTWARE
HR_LEAVE
HR_DOCUMENT
HR_RECRUITMENT
HR_ONBOARDING
FINANCE_INVOICE
FINANCE_EXPENSE
FINANCE_PAYMENT
FINANCE_BUDGET
GENERAL_REQUEST

Allowed priorities:
low
medium
high

Return only valid JSON with this exact structure:
{
    "category": "...",
    "priority": "...",
    "assigned_team": "...",
    "next_step": "..."
} 

Do not add explanation.
Do not use markdown.
                """,
            },
            {
                "role": "user",
                "content": state["question"],
            },
        ],
    )

    classification_text = response.choices[0].message.content.strip()
    classification = json.loads(classification_text)

    return{
        **state,
        "tool_used": "request_classifier",
        "classification": classification,
        "answer": "Request classified",
    }


def request_retriever_node(state: AssistantState) -> AssistantState:
    category = state["classification"]["category"]

    if category.startswith("IT_"):
        context = it_retriever(state["question"])
        tool_used = "it_retriever"

    elif category.startswith("HR_"):
        context = hr_retriever(state["question"])
        tool_used = "hr_retriever"

    elif category.startswith("FINANCE_"):
        context = finance_retriever(state["question"])
        tool_used = "finance_retriever"

    else:
        context = []
        tool_used = "request_retriever"

    return {
        **state,
        "retrieved_context": context,
        "tool_used": tool_used,
    }


def ticket_node(state: AssistantState) -> AssistantState:
    ticket = create_ticket(
        question=state["question"],
        classification=state["classification"],
    )

    return {
        **state,
        "ticket": ticket,
    }


def fallback_node(state: AssistantState) -> AssistantState:
    return{
        **state,
        "answer": "FALLBACK route selected",
    }



def answer_generator_node(state: AssistantState) -> AssistantState:
    context_text = "\n\n".join(
        chunk["text"] for chunk in state["retrieved_context"]
    )

    response = openai_client.chat.completions.create(
        model="openai/gpt-4.1-nano",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content":"""
You are a company AI assistant.


Answer the user's question using only the provided company context.audio=

Rules:
-Do not use outside knowledge.
-Do not guess.
-If the answer is not in the context, say:
I could not find this information in the available company documents.
-Answer only in English.
                    """,     
            },
            {
                "role": "user",
                "content": f"""
Question:
{state["question"]}

Company context:
{context_text}
                """,
            },
        ],
    )

    answer = response.choices[0].message.content.strip()

    return {
        **state,
        "answer": answer,
    }


def route_after_answer_generator(state: AssistantState) -> str:
    if state["route"] == "REQUEST":
        return "ticket"
    
    return"final"


def final_response_node(state: AssistantState) -> AssistantState:
    sources = []

    for chunk in state ["retrieved_context"]:
        sources.append({
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "document_title": chunk["document_title"],
            "section": chunk["section"],
        })

    return {
        **state,
        "sources": sources,
    }


graph_builder = StateGraph(AssistantState)

graph_builder.add_node("router_node", router_node)

graph_builder.add_node("hr_retriever_node", hr_node)
graph_builder.add_node("finance_retriever_node", finance_node)
graph_builder.add_node("it_retriever_node", it_node)

graph_builder.add_node("request_classifier_node", request_node)
graph_builder.add_node("request_retriever_node", request_retriever_node)
graph_builder.add_node("fallback_node", fallback_node)

graph_builder.add_node("answer_generator_node", answer_generator_node)
graph_builder.add_node("final_response_node", final_response_node)
graph_builder.add_node("ticket_node", ticket_node)


graph_builder.add_edge(START, "router_node")


graph_builder.add_conditional_edges(
    "router_node",
    route_after_router,
    {
        "HR": "hr_retriever_node",
        "FINANCE": "finance_retriever_node",
        "IT": "it_retriever_node",
        "REQUEST": "request_classifier_node",
        "FALLBACK": "fallback_node",
    },
)

graph_builder.add_conditional_edges(
    "answer_generator_node",
    route_after_answer_generator,
    {
        "ticket": "ticket_node",
        "final": "final_response_node",
    },
)


graph_builder.add_edge("hr_retriever_node", "answer_generator_node")
graph_builder.add_edge("finance_retriever_node", "answer_generator_node")
graph_builder.add_edge("it_retriever_node", "answer_generator_node")
graph_builder.add_edge("request_classifier_node", "request_retriever_node")
graph_builder.add_edge("fallback_node", END)
graph_builder.add_edge("final_response_node", END)
graph_builder.add_edge("request_retriever_node", "answer_generator_node")
graph_builder.add_edge("ticket_node", "final_response_node")
graph = graph_builder.compile()


if __name__ == "__main__":
    result = graph.invoke({
        "question": "I lost access to Salesforce.",
        "route": "",
        "answer": "",
        "retrieved_context": [],
        "sources": [],
        "tool_used": "",
        "classification": {},
        "ticket": {},
    })

    print(result)