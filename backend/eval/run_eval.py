import argparse
import json
import os
import warnings
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI
from langsmith import Client

warnings.filterwarnings("ignore", category=DeprecationWarning, module="ragas")

import ragas.messages as ragas_messages
from ragas import evaluate
from ragas.dataset_schema import (
    EvaluationDataset,
    MultiTurnSample,
    SingleTurnSample,
)
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.messages import ToolCall
from ragas.metrics import (
    AgentGoalAccuracyWithReference,
    AnswerRelevancy,
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ToolCallAccuracy,
)
from ragas.run_config import RunConfig

from backend.agent.graph import ask_with_trace


# Judge LLM/embeddings are deliberately not the agent's own Gemini/BGE stack -
# grading a model with itself (or the same embedding space its retrieval was
# built on) risks self-preference bias and shared blind spots. Judge LLM runs
# via OpenRouter (requires OPENROUTER_API_KEY) rather than locally, for judge
# capacity/reliability this model needs - see PHASE4_PLAN.md Block 2 notes for
# why (judge model went through a few iterations to get here).
#
# EVAL_JUDGE_BACKEND (openrouter|gemini, default openrouter) lets a caller
# swap which model judges - e.g. cross-judging runs where the agent itself
# is on the other backend (agent=gemini/judge=openrouter, or
# agent=openrouter/judge=gemini), so the judge is never the same backend as
# the agent it's grading.
def _get_judge_llm() -> LangchainLLMWrapper:
    backend = os.getenv("EVAL_JUDGE_BACKEND", "openrouter")
    if backend == "openrouter":
        model = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-super-120b-a12b:free")
        return LangchainLLMWrapper(
            ChatOpenAI(model=model, base_url="https://openrouter.ai/api/v1", api_key=os.getenv("OPENROUTER_API_KEY"))
        )
    if backend == "gemini":
        model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
        return LangchainLLMWrapper(ChatGoogleGenerativeAI(model=model))
    raise ValueError(f"Unknown EVAL_JUDGE_BACKEND: {backend!r} (expected 'openrouter' or 'gemini')")


_JUDGE_LLM = _get_judge_llm()
_JUDGE_EMBEDDINGS = LangchainEmbeddingsWrapper(GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"))

# OpenRouter's free-tier cap is 20 requests/minute account-wide (not per model) -
# keep concurrency modest so we don't burst past it and rely on RunConfig's
# built-in retry/backoff for the rest. EVAL_MAX_WORKERS lets a caller lower
# this further (e.g. to 1) when running on a memory-constrained machine - a
# real 3-worker run was OOM-killed by the OS partway through.
_RUN_CONFIG = RunConfig(timeout=300, max_workers=int(os.getenv("EVAL_MAX_WORKERS", "3")))


def _extract_contexts(messages: list) -> list[str]:
    contexts = []
    for m in messages:
        if not isinstance(m, ToolMessage):
            continue
        try:
            payload = json.loads(m.content)
        except (json.JSONDecodeError, TypeError):
            continue
        for result in payload.get("results", []):
            text = result.get("chunk_text")
            if text:
                contexts.append(text)
    return contexts


def _content_to_str(content) -> str:
    """Flatten Gemini's list-of-content-blocks message content to a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return str(content)


def _to_ragas_messages(messages: list) -> list:
    """Convert LangChain messages to ragas's message format.

    Not using ragas.integrations.langgraph.convert_to_ragas_messages because
    it reads tool calls from additional_kwargs["tool_calls"] (OpenAI/Groq's
    raw format) - Gemini's tool calls live in the standardized .tool_calls
    attribute instead, so that helper silently produces empty tool-call lists
    for our agent.
    """
    out = []
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append(ragas_messages.HumanMessage(content=_content_to_str(m.content)))
        elif isinstance(m, AIMessage):
            tool_calls = [ragas_messages.ToolCall(name=tc["name"], args=tc["args"]) for tc in (m.tool_calls or [])]
            out.append(ragas_messages.AIMessage(content=_content_to_str(m.content), tool_calls=tool_calls or None))
        elif isinstance(m, ToolMessage):
            out.append(ragas_messages.ToolMessage(content=_content_to_str(m.content)))
    return out


def _trace_url(run_id: str) -> str | None:
    try:
        client = Client()
        return client.get_run_url(run=client.read_run(run_id))
    except Exception:  # noqa: BLE001 - best-effort trace link, any failure just omits it
        return None


def run_single_query(entry: dict) -> dict:
    """Run one dataset entry through the agent and build both RAGAS sample tracks."""
    trace = ask_with_trace(entry["query"], thread_id=str(uuid4()))
    contexts = _extract_contexts(trace["messages"])

    single_turn = SingleTurnSample(
        user_input=entry["query"],
        response=trace["answer"].answer,
        retrieved_contexts=contexts,
        reference=entry["reference_answer"],
    )
    multi_turn = MultiTurnSample(
        user_input=_to_ragas_messages(trace["messages"]),
        reference=entry["reference_answer"],
        reference_tool_calls=[
            ToolCall(name=c["tool"], args=c["args"]) for c in entry["reference_tool_calls"]
        ],
    )
    return {
        "id": entry["id"],
        "query": entry["query"],
        "single_turn_sample": single_turn,
        "multi_turn_sample": multi_turn,
        "trace_url": _trace_url(trace["run_id"]),
    }


def run_eval(dataset_path: Path, report_path: Path) -> dict:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    per_query = [run_single_query(entry) for entry in dataset]

    single_ds = EvaluationDataset(samples=[q["single_turn_sample"] for q in per_query])
    multi_ds = EvaluationDataset(samples=[q["multi_turn_sample"] for q in per_query])

    single_result = evaluate(
        single_ds,
        metrics=[Faithfulness(), AnswerRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=_JUDGE_LLM,
        embeddings=_JUDGE_EMBEDDINGS,
        run_config=_RUN_CONFIG,
    )
    multi_result = evaluate(
        multi_ds,
        metrics=[ToolCallAccuracy(), AgentGoalAccuracyWithReference()],
        llm=_JUDGE_LLM,
        run_config=_RUN_CONFIG,
    )

    single_scores = single_result.to_pandas().to_dict(orient="records")
    multi_scores = multi_result.to_pandas().to_dict(orient="records")

    report = {
        "run_at": datetime.now(UTC).isoformat(),
        "agent_backend": os.getenv("LLM_BACKEND", "gemini"),
        "judge_model": getattr(_JUDGE_LLM.langchain_llm, "model_name", None)
        or getattr(_JUDGE_LLM.langchain_llm, "model", None),
        "dataset_path": str(dataset_path),
        "queries": [
            {
                "id": q["id"],
                "query": q["query"],
                "trace_url": q["trace_url"],
                "single_turn_scores": single_scores[i],
                "multi_turn_scores": multi_scores[i],
            }
            for i, q in enumerate(per_query)
        ],
        "single_turn_summary": single_result._repr_dict if hasattr(single_result, "_repr_dict") else dict(single_result),
        "multi_turn_summary": multi_result._repr_dict if hasattr(multi_result, "_repr_dict") else dict(multi_result),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def _default_report_path() -> Path:
    """Timestamped path so repeat runs build up a history instead of overwriting each other."""
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("backend/eval/reports") / f"report_{ts}.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("tests/eval/dataset.json"))
    parser.add_argument("--report", type=Path, default=None, help="Defaults to a timestamped file under backend/eval/reports/")
    args = parser.parse_args()

    report_path = args.report or _default_report_path()
    run_eval(args.dataset, report_path)
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
