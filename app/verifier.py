import re
import os
from typing import Dict, List

import numpy as np


CLAIM_PATTERN = re.compile(r"(?<=[.!?])\s+|(?:^|\n)(?=[A-Z])")


def split_claims(answer: str) -> List[str]:
    answer = answer.strip()
    if not answer:
        return []
    claims = [claim.strip() for claim in re.split(r"(?<=[.!?])\s+", answer)]
    return [claim for claim in claims if len(claim) > 8]


class Verifier:
    def __init__(self, rag_engine) -> None:
        self.rag_engine = rag_engine

    def verify(
        self,
        answer: str,
        sources: List[Dict],
        question: str,
    ) -> Dict:
        threshold = float(os.getenv("ABSTENTION_THRESHOLD", "0.25"))
        top_similarity = float(sources[0].get("cosine_score", sources[0].get("score", 0))) if sources else 0.0
        if not sources or top_similarity < threshold:
            closest_page = sources[0].get("page") if sources else None
            answer_text = (
                "I abstained: the retrieved evidence was not sufficiently relevant."
                + (f" The closest related page is page {closest_page}." if closest_page else "")
            )
            return {
                "groundedness_score": 0.0,
                "faithfulness": 0.0,
                "verdict": "Abstained",
                "abstained": True,
                "closest_page": closest_page,
                "claims": [
                    {
                        "claim": claim,
                        "supported": False,
                        "confidence": 0.0,
                        "evidence": "",
                    }
                    for claim in split_claims(answer)
                ],
                "knowledge_gaps": [question],
                "answer": answer_text,
            }

        if not sources:
            return {"groundedness_score": 0.0}

        source_vectors = self.rag_engine.embed_texts([source["text"] for source in sources])
        claim_results = []
        confidence_values = []
        knowledge_gaps = []

        for claim in split_claims(answer):
            claim_vector = self.rag_engine.embed_text(claim)
            similarities = source_vectors @ claim_vector
            best_index = int(np.argmax(similarities))
            confidence = float(np.clip(similarities[best_index], 0.0, 1.0))
            supported = confidence >= 0.25
            evidence = sources[best_index]["text"][:500] if supported else ""
            claim_results.append(
                {
                    "claim": claim,
                    "supported": supported,
                    "confidence": round(confidence, 4),
                    "evidence": evidence,
                }
            )
            confidence_values.append(confidence)
            if not supported:
                knowledge_gaps.append(claim)

        groundedness = (
            float(np.mean(confidence_values)) if confidence_values else 0.0
        )
        groundedness = round(float(np.clip(groundedness, 0.0, 1.0)), 4)
        faithfulness = round(groundedness * 100.0, 2)
        if not claim_results:
            verdict = "Abstained"
        elif groundedness >= 0.70:
            verdict = "Grounded"
        elif groundedness >= 0.40:
            verdict = "Partially Grounded"
        else:
            verdict = "Likely Hallucinated"

        if groundedness < 0.25:
            knowledge_gaps.insert(0, question)

        return {
            "groundedness_score": groundedness,
            "faithfulness": faithfulness,
            "verdict": verdict,
            "abstained": False,
            "closest_page": sources[0].get("page"),
            "answer": answer,
            "claims": claim_results,
            "knowledge_gaps": list(dict.fromkeys(knowledge_gaps)),
        }
