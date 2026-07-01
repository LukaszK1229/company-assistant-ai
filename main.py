from fastapi import FastAPI
from pydantic import BaseModel
from graph import graph


app = FastAPI()


class QueryRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/query")
def query(request: QueryRequest):
    result = graph.invoke({
        "question": request.question,
        "route": "",
        "answer": "",
        "retrieved_context": [],
        "sources": [],
        "tool_used": "",
        "classification": {},
        "ticket": {},
    })

    return {
        "answer": result["answer"],
        "route": result["route"],
        "tool_used": result["tool_used"],
        "classification": result.get("classification", {}),
        "ticket": result.get("ticket", {}),
        "sources": result.get("sources", []),
    }