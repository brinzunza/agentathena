"""The agent runtime's endpoints: evaluation sets, experiments, prices and the monitor (see app/agent_runtime.py)."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

import agent_runtime
import chat_manager
import eval_sets
import model_prices

router = APIRouter()


def _require_chat(chat_id: str) -> None:
    if not chat_manager.chat_exists(chat_id):
        raise HTTPException(status_code=404, detail=f"chat not found: {chat_id}")


def _bad(error: Exception, status: int = 422):
    raise HTTPException(status_code=status, detail=str(error))


class EvalSetBody(BaseModel):
    cases: List[Dict[str, Any]]


class HistoryImport(BaseModel):
    limit: int = 20


class ExperimentBody(BaseModel):
    spec: Dict[str, Any]
    confirm: bool = False


class ApplyBody(BaseModel):
    variant: Optional[str] = None


class PricesBody(BaseModel):
    prices: Dict[str, Dict[str, Any]]


@router.get("/chats/{chat_id}/evals")
def read_evals(chat_id: str):
    """The questions this chat's agent is measured on, and the rules for a good answer"""
    _require_chat(chat_id)
    return {"cases": eval_sets.load(chat_id)}


@router.put("/chats/{chat_id}/evals")
def write_evals(chat_id: str, body: EvalSetBody):
    _require_chat(chat_id)
    try:
        return {"cases": eval_sets.save(chat_id, body.cases)}
    except ValueError as error:
        _bad(error)


@router.post("/chats/{chat_id}/evals/from-history")
def evals_from_history(chat_id: str, body: HistoryImport):
    """Start (or extend) the set with the questions this chat has been asked, each only needing an answer for now"""
    _require_chat(chat_id)
    have = {c["question"].strip().lower() for c in eval_sets.load(chat_id)}
    asked = []
    for message in chat_manager.get_messages(chat_id):
        text = str(message.get("content") or "").strip()
        if message.get("role") == "user" and text and not text.startswith("/") and text.lower() not in have:
            have.add(text.lower())
            asked.append(text[:eval_sets.MAX_QUESTION])
    kept = eval_sets.load(chat_id)
    try:
        cases = eval_sets.save(chat_id, kept + eval_sets.from_questions(asked[-max(1, min(body.limit, 100)):]))
    except ValueError as error:
        _bad(error)
    return {"cases": cases, "added": len(cases) - len(kept)}


@router.get("/chats/{chat_id}/runtime/stats")
def runtime_stats(chat_id: str, limit: int = 200):
    """How the agent has been doing in ordinary use: time, tokens, cost and tool reliability, from saved traces"""
    _require_chat(chat_id)
    return agent_runtime.live_stats(chat_id, max(1, min(limit, 1000)))


@router.get("/runtime/prices")
def read_prices():
    return model_prices.table()


@router.put("/runtime/prices")
def write_prices(body: PricesBody):
    try:
        model_prices.save_overrides(body.prices)
    except ValueError as error:
        _bad(error)
    return model_prices.table()


@router.get("/chats/{chat_id}/experiments/presets")
def experiment_presets(chat_id: str):
    """Dimensions worth trying, ready to put in an experiment, for this chat's current settings"""
    _require_chat(chat_id)
    config = chat_manager.get_config(chat_id)
    return {"presets": [{"name": name, "title": title, "about": about, "dimensions": agent_runtime.preset_dimensions(name, config)}
                        for name, (title, about) in agent_runtime.PRESETS.items()],
            "objective": {"lambda": agent_runtime.DEFAULT_LAMBDA, "mu": agent_runtime.DEFAULT_MU}}


def _spec_for(chat_id: str, raw: dict):
    config = chat_manager.get_config(chat_id)
    spec = agent_runtime.clean_spec(raw, config, [c["id"] for c in eval_sets.load(chat_id)])
    return spec, config


@router.post("/chats/{chat_id}/experiments/plan")
def plan_experiment(chat_id: str, body: Dict[str, Any]):
    """What an experiment would run and what it may cost, before anything is asked of a model"""
    _require_chat(chat_id)
    try:
        spec, config = _spec_for(chat_id, body)
    except ValueError as error:
        _bad(error)
    return agent_runtime.plan(chat_id, spec, config)


@router.post("/chats/{chat_id}/experiments")
def start_experiment(chat_id: str, body: ExperimentBody):
    """Begin an experiment in the background. It sends questions to the chat's model, so `confirm` must be true."""
    _require_chat(chat_id)
    if not body.confirm:
        raise HTTPException(status_code=400, detail="an experiment asks the model many questions. plan it first, then send confirm: true")
    try:
        started = agent_runtime.start(chat_id, body.spec)
    except ValueError as error:
        _bad(error, 409 if "running" in str(error) else 422)
    return _brief(started)


def _brief(experiment: dict) -> dict:
    return {key: experiment[key] for key in ("id", "status", "created", "progress", "spent") if key in experiment} | {"name": experiment["spec"]["name"]}


@router.get("/chats/{chat_id}/experiments")
def list_experiments(chat_id: str):
    _require_chat(chat_id)
    return {"experiments": agent_runtime.listing(chat_id)}


@router.get("/chats/{chat_id}/experiments/{experiment_id}")
def read_experiment(chat_id: str, experiment_id: str):
    _require_chat(chat_id)
    try:
        return agent_runtime.load(chat_id, experiment_id)
    except ValueError as error:
        _bad(error, 404)


@router.post("/chats/{chat_id}/experiments/{experiment_id}/stop")
def stop_experiment(chat_id: str, experiment_id: str):
    _require_chat(chat_id)
    return {"stopping": agent_runtime.stop(experiment_id)}


@router.post("/chats/{chat_id}/experiments/{experiment_id}/apply")
def apply_experiment(chat_id: str, experiment_id: str, body: ApplyBody):
    """Put a variant's settings (the recommended one unless named) on this chat"""
    _require_chat(chat_id)
    try:
        return agent_runtime.apply(chat_id, experiment_id, body.variant)
    except ValueError as error:
        _bad(error, 404 if "no experiment" in str(error) or "no variant" in str(error) else 422)


@router.delete("/chats/{chat_id}/experiments/{experiment_id}")
def delete_experiment(chat_id: str, experiment_id: str):
    _require_chat(chat_id)
    try:
        agent_runtime.delete(chat_id, experiment_id)
    except ValueError as error:
        _bad(error, 409 if "running" in str(error) else 404)
    return {"status": "success"}
