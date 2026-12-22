"""The feature as a small HTTP service. ch15/run_service.py calls it in-process."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from .extract import ExtractionError
from .lexa import Lexa, build
from .qa import Answer
from .reliability import Unavailable
from .schema import ContractTerms

app = FastAPI(title="Lexa contract service")


@lru_cache
def get_lexa() -> Lexa:
    """One Lexa for the process. Tests replace this dependency with their own."""
    return build()[0]


LexaDep = Annotated[Lexa, Depends(get_lexa)]


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class TermsResponse(BaseModel):
    contract_id: str
    terms: ContractTerms
    attempts: int
    unverified: dict[str, str]  # fields a lawyer must check by hand, and why


def known(lexa: Lexa, contract_id: str) -> str:
    if contract_id not in lexa.contracts:
        raise HTTPException(status_code=404, detail="Unknown contract")
    return contract_id


@app.exception_handler(Unavailable)
def model_unavailable(request: Request, exc: Unavailable) -> JSONResponse:
    return JSONResponse(status_code=503, headers={"Retry-After": "30"},
                        content={"detail": "The assistant is unavailable. The contract is unaffected; try again shortly."})


@app.exception_handler(ExtractionError)
def extraction_failed(request: Request, exc: ExtractionError) -> JSONResponse:
    return JSONResponse(status_code=502, content={"detail": "The terms could not be extracted reliably."})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/contracts/{contract_id}/terms")
def terms(contract_id: str, lexa: LexaDep) -> TermsResponse:
    result = lexa.extract(known(lexa, contract_id))
    return TermsResponse(contract_id=contract_id, terms=result.terms, attempts=result.attempts, unverified=result.unverified)


@app.post("/contracts/{contract_id}/ask")
def ask(contract_id: str, body: Question, lexa: LexaDep) -> Answer:
    return lexa.ask(known(lexa, contract_id), body.question)


@app.post("/contracts/{contract_id}/ask/stream", response_class=EventSourceResponse)
def ask_stream(contract_id: str, body: Question, lexa: LexaDep) -> Iterable[ServerSentEvent]:
    known(lexa, contract_id)
    try:
        for event, data in lexa.ask_stream(contract_id, body.question):
            yield ServerSentEvent(event=event, data=data)
    except Unavailable:
        # The response has started, so the status code is already 200. Report the failure as an event.
        yield ServerSentEvent(event="error", data={"message": "The assistant is unavailable. Try again shortly."})


@app.get("/usage")
def usage(lexa: LexaDep) -> dict:
    return {"usd": round(lexa.ledger.usd, 5), "by_purpose": lexa.ledger.summary()}
