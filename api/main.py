import os
from datetime import date
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api.market import market_data
from api.ledger import router as ledger_router
from src.predict import predict


class MarketDate(BaseModel):
    data_as_of: date
    stale: bool


class Read(MarketDate):
    probability_up: float
    training_base_rate: float
    top_factors: list[str]
    dev_auc: float
    dev_accuracy: float
    holdout_auc: float
    holdout_auc_ci_95: tuple[float, float]


class ClosePoint(BaseModel):
    date: date
    close: float


class StrategyReturns(BaseModel):
    signal: float
    buy_and_hold: float
    matched_exposure: float


class EconomicCheck(BaseModel):
    development: StrategyReturns
    holdout: StrategyReturns


class Summary(BaseModel):
    dev_auc: float
    holdout_auc: float
    holdout_auc_ci_95: tuple[float, float]
    cagr_at_5bps_per_side: EconomicCheck


class History(MarketDate):
    series: list[ClosePoint]
    summary: Summary


summary = Summary.model_validate_json(Path(__file__).with_name("summary.json").read_bytes())
app = FastAPI(title="SENSEX Market Read")
app.include_router(ledger_router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip().rstrip("/")
        for origin in os.getenv("SENSEX_CORS_ORIGIN", "http://localhost:3000").split(",")
        if origin.strip()
    ],
    allow_methods=["GET"],
)


@app.get("/api/read", response_model=Read)
def read():
    prices, stale = market_data("3mo")
    result = predict(prices)
    wording = {"raises": "raises", "lowers": "lowers", "unchanged": "does not change"}
    result["top_factors"] = [
        f"{factor['factor']} {wording[factor['effect']]} the estimated chance of an up day."
        for factor in result["top_factors"]
    ]
    return Read(**result, data_as_of=prices.index[-1].date(), stale=stale,
                holdout_auc=summary.holdout_auc, holdout_auc_ci_95=summary.holdout_auc_ci_95)


@app.get("/api/history", response_model=History)
def history():
    prices, stale = market_data("5y")
    series = [ClosePoint(date=day.date(), close=close) for day, close in prices.Close.items()]
    return History(series=series, summary=summary, data_as_of=series[-1].date, stale=stale)
