# Company Assistant AI (MVP)

## Overview

Company Assistant AI is a LangGraph-based workflow orchestration system designed to support internal company operations across multiple departments.

The system combines:

* Multi-Domain RAG (HR, Finance, IT)
* Request Classification
* Workflow Routing
* Tool Calling
* Ticket Creation
* FastAPI API Layer

The goal of this MVP was to validate how LangGraph can orchestrate business workflows that combine document retrieval and operational actions.

This project is intentionally focused on workflow orchestration rather than building a production-ready enterprise platform.

---

## Architecture

User Question
↓
Router
↓
HR / Finance / IT / Request
↓
Retriever Selection
↓
Qdrant Knowledge Base
↓
Answer Generation
↓
Optional Tool Execution
↓
Ticket Creation
↓
API Response

---

## Features

### Multi-Domain Knowledge Retrieval

The system maintains separate knowledge collections for:

* HR
* Finance
* IT

Each collection is indexed independently and queried through dedicated retrievers.

---

### Request Classification

Operational requests are classified into structured categories such as:

* IT_ACCESS
* IT_INCIDENT
* HR_LEAVE
* HR_DOCUMENT
* FINANCE_INVOICE
* FINANCE_PAYMENT

The classification result determines how the workflow proceeds.

---

### Workflow Routing

LangGraph is used as the orchestration layer.

The router decides whether a request should:

* Retrieve knowledge from company documents
* Trigger request-processing workflows
* Execute operational tools

---

### Ticket Creation Tool

For operational requests, the system can automatically create tickets.

Current MVP implementation stores tickets in SQLite.

Example:

```json
{
  "ticket_id": 1,
  "status": "OPEN"
}
```

The same architecture can later be connected to:

* Jira
* ServiceNow
* Zendesk
* Internal Ticketing Systems

---

### API Layer

FastAPI exposes the assistant through REST endpoints.

Endpoints:

GET /health

POST /query

Example request:

```json
{
  "question": "I lost access to Salesforce."
}
```

Example response:

```json
{
  "answer": "Questions regarding Salesforce access should be directed to IT Support.",
  "route": "REQUEST",
  "tool_used": "it_retriever",
  "classification": {
    "category": "IT_ACCESS",
    "priority": "high"
  },
  "ticket": {
    "ticket_id": 1,
    "status": "OPEN"
  }
}
```

---

## Technology Stack

* Python
* LangGraph
* FastAPI
* OpenRouter
* Qdrant
* SQLite
* Docker 
* Google Cloud Platform (GCP)

---

## MVP Scope

The objective of this MVP was to validate:

* Graph-based workflow orchestration
* Multi-domain retrieval architecture
* Request classification workflows
* Tool calling patterns
* Ticket creation workflows

The project was intentionally kept focused on core workflow functionality.

The following areas are outside the scope of this MVP:

* Advanced Observability
* Centralized Logging
* Delta Ingestion
* Authentication / Authorization
* Production Deployment Automation
* Monitoring & Alerting

These components can be added in future iterations without changing the overall architecture.

---

## Future Improvements

Potential next steps:

* Jira Integration
* ServiceNow Integration
* Slack Notifications
* Email Actions
* Delta Ingestion Pipeline
* Observability Layer
* Human Approval Workflows

---

## Project Goal

The purpose of this project is not to build a chatbot.

The purpose is to demonstrate how LangGraph can orchestrate business workflows that combine:

* Knowledge Retrieval
* Classification
* Routing
* Tool Calling
* Operational Actions

within a single workflow-driven architecture.



## Getting Started

### 1. Clone the repository

```bash
git clone <repository-url>
cd company-assistant-ai
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment:

Windows

```bash
.venv\Scripts\activate
```

Linux / macOS

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file:

```text
OPENROUTER_API_KEY=your_api_key
QDRANT_URL=http://localhost:6333
```

### 5. Start Qdrant

Run a local Qdrant instance (Docker recommended).

### 6. Index the documents

```bash
python ingest.py
```

### 7. Start the API

```bash
uvicorn main:app --reload
```

The API will be available at:

```
http://127.0.0.1:8000
```

Swagger UI:

```
http://127.0.0.1:8000/docs
```