"""Sanitized 3-stage LLM Council orchestration interface."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from openrouter_protocol import CouncilConfig, ModelTransport, OpenRouterClient


def parse_ranking_from_text(ranking_text: str) -> List[str]:
    """Parse the 'FINAL RANKING:' section from a Stage 2 evaluation response."""
    if "FINAL RANKING:" in ranking_text:
        parts = ranking_text.split("FINAL RANKING:")
        if len(parts) >= 2:
            ranking_section = parts[1]
            numbered_matches = re.findall(r"\d+\.\s*Response [A-Z]", ranking_section)
            if numbered_matches:
                return [
                    re.search(r"Response [A-Z]", match).group()
                    for match in numbered_matches
                ]
            return re.findall(r"Response [A-Z]", ranking_section)
    return re.findall(r"Response [A-Z]", ranking_text)


def calculate_aggregate_rankings(
    stage2_results: List[Dict[str, Any]],
    label_to_model: Dict[str, str],
) -> List[Dict[str, Any]]:
    """Aggregate peer rankings across all evaluators (lower average_rank is better)."""
    model_positions: Dict[str, List[int]] = defaultdict(list)

    for ranking in stage2_results:
        parsed_ranking = parse_ranking_from_text(ranking["ranking"])
        for position, label in enumerate(parsed_ranking, start=1):
            if label in label_to_model:
                model_name = label_to_model[label]
                model_positions[model_name].append(position)

    aggregate = []
    for model, positions in model_positions.items():
        if positions:
            avg_rank = sum(positions) / len(positions)
            aggregate.append(
                {
                    "model": model,
                    "average_rank": round(avg_rank, 2),
                    "rankings_count": len(positions),
                }
            )

    aggregate.sort(key=lambda item: item["average_rank"])
    return aggregate


class CouncilOrchestrator:
    """Coordinates Stage 1 responses, Stage 2 anonymized peer review, and Stage 3 synthesis."""

    def __init__(
        self,
        transport: Optional[ModelTransport] = None,
        config: Optional[CouncilConfig] = None,
    ) -> None:
        self.config = config or CouncilConfig()
        self.transport: ModelTransport = transport or OpenRouterClient(self.config)

    async def stage1_collect_responses(self, user_query: str) -> List[Dict[str, Any]]:
        """Stage 1: Collect individual first-opinion responses in parallel."""
        messages = [{"role": "user", "content": user_query}]
        responses = await self.transport.query_models_parallel(
            self.config.council_models, messages
        )
        return [
            {"model": model, "response": response.get("content", "")}
            for model, response in responses.items()
            if response is not None
        ]

    async def stage2_collect_rankings(
        self,
        user_query: str,
        stage1_results: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
        """Stage 2: Anonymize Stage 1 outputs as Response A..Z and collect peer rankings."""
        labels = [chr(65 + idx) for idx in range(len(stage1_results))]
        label_to_model = {
            f"Response {label}": result["model"]
            for label, result in zip(labels, stage1_results)
        }
        responses_text = "\n\n".join(
            f"Response {label}:\n{result['response']}"
            for label, result in zip(labels, stage1_results)
        )

        ranking_prompt = (
            f"You are evaluating different responses to the following question:\n\n"
            f"Question: {user_query}\n\n"
            f"Here are the responses from different models (anonymized):\n\n"
            f"{responses_text}\n\n"
            "Your task:\n"
            "1. First, evaluate each response individually. Explain strengths and weaknesses.\n"
            "2. Then, at the very end, provide a final ranking.\n\n"
            'IMPORTANT: Start with "FINAL RANKING:" followed by a numbered list '
            '(e.g., "1. Response A") with no extra text in the ranking section.'
        )

        responses = await self.transport.query_models_parallel(
            self.config.council_models,
            [{"role": "user", "content": ranking_prompt}],
        )

        stage2_results = []
        for model, response in responses.items():
            if response is not None:
                full_text = response.get("content", "")
                stage2_results.append(
                    {
                        "model": model,
                        "ranking": full_text,
                        "parsed_ranking": parse_ranking_from_text(full_text),
                    }
                )
        return stage2_results, label_to_model

    async def stage3_synthesize_final(
        self,
        user_query: str,
        stage1_results: List[Dict[str, Any]],
        stage2_results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Stage 3: Chairman model synthesizes Stage 1 & Stage 2 into a final answer."""
        stage1_text = "\n\n".join(
            f"Model: {result['model']}\nResponse: {result['response']}"
            for result in stage1_results
        )
        stage2_text = "\n\n".join(
            f"Model: {result['model']}\nRanking: {result['ranking']}"
            for result in stage2_results
        )

        chairman_prompt = (
            "You are the Chairman of an LLM Council. Multiple AI models have provided "
            "responses to a user's question, and then ranked each other's responses.\n\n"
            f"Original Question: {user_query}\n\n"
            f"STAGE 1 - Individual Responses:\n{stage1_text}\n\n"
            f"STAGE 2 - Peer Rankings:\n{stage2_text}\n\n"
            "Synthesize all of this information into a single, comprehensive, accurate answer."
        )

        response = await self.transport.query_model(
            self.config.chairman_model,
            [{"role": "user", "content": chairman_prompt}],
        )
        if response is None:
            return {
                "model": self.config.chairman_model,
                "response": "Error: Unable to generate final synthesis.",
            }
        return {
            "model": self.config.chairman_model,
            "response": response.get("content", ""),
        }

    async def generate_conversation_title(self, user_query: str) -> str:
        """Generate a concise 3-5 word conversation title using the fast title model."""
        prompt = (
            "Generate a very short title (3-5 words maximum) that summarizes the following "
            "question. Do not use quotes or punctuation.\n\n"
            f"Question: {user_query}\n\nTitle:"
        )
        response = await self.transport.query_model(
            self.config.title_model,
            [{"role": "user", "content": prompt}],
            timeout=30.0,
        )
        if response is None:
            return "New Conversation"
        title = response.get("content", "New Conversation").strip().strip("\"'")
        return title[:47] + "..." if len(title) > 50 else title

    async def run_full_council(
        self, user_query: str
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
        """Execute Stage 1, Stage 2, aggregate ranking, and Stage 3 synthesis."""
        stage1_results = await self.stage1_collect_responses(user_query)
        if not stage1_results:
            return (
                [],
                [],
                {
                    "model": "error",
                    "response": "All models failed to respond. Please try again.",
                },
                {},
            )

        stage2_results, label_to_model = await self.stage2_collect_rankings(
            user_query, stage1_results
        )
        aggregate_rankings = calculate_aggregate_rankings(stage2_results, label_to_model)
        stage3_result = await self.stage3_synthesize_final(
            user_query, stage1_results, stage2_results
        )
        metadata = {
            "label_to_model": label_to_model,
            "aggregate_rankings": aggregate_rankings,
        }
        return stage1_results, stage2_results, stage3_result, metadata
