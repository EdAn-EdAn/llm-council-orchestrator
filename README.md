# LLM Council Orchestrator

![LLM Council Hero Banner](hero_banner.svg)

![LLM Council Illustration](header.jpg)

A sanitized, modular Python interface and FastAPI schema package extracted from the **LLM Council** 3-stage multi-model deliberation architecture. Instead of relying on a single LLM, queries are dispatched in parallel to a council of frontier models via OpenRouter, anonymized for blind peer review, scored by aggregate rank, and synthesized by a designated Chairman model.

## Architecture Explainer

Watch the 4:3 Ligne-Claire architecture walkthrough in [explainer_demo.mp4](explainer_demo.mp4).

<p align="center"><a href="explainer_demo.mp4"><img src="explainer_preview.gif" alt="Watch 4:3 Architecture Explainer (click for full MP4 with audio)" width="85%" /></a></p>

![3-Stage Council Pipeline](architecture_diagram.svg)

## How the 3-Stage Council Works

1. **Stage 1 — First Opinions (`stage1_collect_responses`)**: Dispatches the user prompt concurrently to all `COUNCIL_MODELS` (`openai/gpt-5.1`, `google/gemini-3-pro-preview`, `anthropic/claude-sonnet-4.5`, `x-ai/grok-4`) using `asyncio.gather` via `OpenRouterClient.query_models_parallel`.
2. **Stage 2 — Anonymized Peer Review (`stage2_collect_rankings`)**: Maps Stage 1 outputs to blind labels (`Response A`, `Response B`, ...) via `label_to_model` so evaluators cannot play favorites. Each council model critiques all responses and emits a `FINAL RANKING:` list, parsed by `parse_ranking_from_text` and aggregated by `calculate_aggregate_rankings`.
3. **Stage 3 — Chairman Synthesis (`stage3_synthesize_final`)**: The `CHAIRMAN_MODEL` (`google/gemini-3-pro-preview`) consumes all Stage 1 responses and Stage 2 peer rankings to produce a single synthesized answer.

![Stage 2 Anonymization & Aggregate Ranking](consensus_metrics.svg)

## Repository Files

| File | Purpose |
| :--- | :--- |
| [council_interface.py](council_interface.py) | `CouncilOrchestrator`, 3-stage methods, `FINAL RANKING:` regex parser, aggregate rank calculator |
| [openrouter_protocol.py](openrouter_protocol.py) | `CouncilConfig`, `ModelTransport` protocol, async `OpenRouterClient` |
| [api_schemas.py](api_schemas.py) | Pydantic v2 request/response models, SSE `StreamEvent` types, and 6 FastAPI endpoint contracts |
| [pyproject.toml](pyproject.toml) | Python `>=3.10` package configuration and dependencies (`fastapi`, `httpx`, `pydantic`, `uvicorn`) |
| [benchmark_summary.json](benchmark_summary.json) | Sanitized council configuration, stage pipeline spec, and SSE event schema |
| [hero_banner.svg](hero_banner.svg) | Pure SVG hero banner |
| [architecture_diagram.svg](architecture_diagram.svg) | Pure SVG 3-stage pipeline and SSE stream diagram |
| [consensus_metrics.svg](consensus_metrics.svg) | Pure SVG Stage 2 anonymization and mean rank scoring diagram |
| [header.jpg](header.jpg) | LLM Council header illustration |
| [explainer_demo.mp4](explainer_demo.mp4) | 4:3 (`1280x960` @ 30 fps) Ligne-Claire architecture explainer video |
| [explainer_preview.gif](explainer_preview.gif) | Animated 4:3 (`640x480`) README preview of the architecture explainer |

## FastAPI Endpoints & SSE Stream

Defined in [api_schemas.py](api_schemas.py):

- `GET /` — Health check
- `GET /api/conversations` — List conversation metadata
- `POST /api/conversations` — Create a new conversation
- `GET /api/conversations/{conversation_id}` — Fetch full conversation history
- `POST /api/conversations/{conversation_id}/message` — Run synchronous 3-stage council
- `POST /api/conversations/{conversation_id}/message/stream` — Stream Server-Sent Events (`stage1_start`, `stage1_complete`, `stage2_start`, `stage2_complete`, `stage3_start`, `stage3_complete`, `title_complete`, `complete`, `error`)

## Quick Usage

```python
import asyncio
from council_interface import CouncilOrchestrator

async def main() -> None:
    orchestrator = CouncilOrchestrator()
    stage1, stage2, stage3, metadata = await orchestrator.run_full_council(
        "Compare trade-offs between eventual consistency and strong consistency."
    )
    print("Chairman synthesis:", stage3["response"])
    print("Aggregate rankings:", metadata["aggregate_rankings"])

if __name__ == "__main__":
    # Requires OPENROUTER_API_KEY in environment
    asyncio.run(main())
```

## License

MIT — see [LICENSE](LICENSE).
