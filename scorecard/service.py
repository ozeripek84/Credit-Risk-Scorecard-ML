"""A small web service around the card. Start it with: uv run scorecard serve"""

from __future__ import annotations

from functools import cache
from typing import Annotated, Literal

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from . import webmodel

app = FastAPI(title="Credit scorecard", description="Demonstration only. Not a credit decision, not financial advice.")
YesNo = Literal["yes", "no"]


class Application(BaseModel):
    """What is known on the day of the application. The final term and all later payments are refused with an error."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    amount: float = Field(gt=0, le=5_000_000, description="US dollars; the programme ends at 5 million")
    guaranteed: float = Field(ge=0, le=1, description="share of the loan that the state guarantees")
    rate_gap: float = Field(ge=-15, le=15, description="interest rate minus the usual rate of the month before, points")
    jobs: float = Field(ge=0, le=10_000, description="people who work there")
    fixed_rate: YesNo = "no"
    revolving: YesNo = "no"
    collateral: YesNo = "yes"
    franchise: YesNo = "no"
    owner: str = "corporation"
    business_age: str = "existing"
    programme: str = "general"
    sector: Annotated[str, Field(max_length=40)] = "retail"
    state: Annotated[str, Field(min_length=2, max_length=2)] = "CA"


class Answer(BaseModel):
    score: int = Field(description="points; 20 more halve the odds of a bad loan")
    chance_card: float = Field(description="chance of a charge-off within 36 months, from the card")
    chance_trees: float = Field(description="the same from boosted trees")
    reasons: list[str] = Field(description="the inputs that speak most against the loan, from the card")
    points: dict[str, int]
    warnings: list[str]
    note: str = "A person decides. This is a demonstration on public data of loans that were given."


@cache
def model() -> dict:
    return webmodel.load()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": model()["about"]}


@app.post("/score")
def score(a: Application) -> Answer:
    loan = a.model_dump()
    got = webmodel.predict(model(), loan)
    return Answer(
        score=got["score"],
        chance_card=round(got["card"], 5),
        chance_trees=round(got["trees"], 5),
        reasons=got["reasons"],
        points=got["points"],
        warnings=[
            f"{n}: {loan[n]} was not seen in training; do not trust the result" for n in webmodel.outside(model(), loan)
        ],
    )
