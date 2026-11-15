
import json
import re


class GenerationEvaluator:
    """
    Evaluate generated RAG answers using an LLM judge.

    The supplied LLM must expose:
        generate(system_prompt, user_prompt, temperature, max_tokens)
    """

    SYSTEM_PROMPT = """
You are an impartial evaluator of Retrieval-Augmented Generation systems.

Evaluate the answer using only the supplied question, reference answer,
retrieved context and generated answer.

Return ONLY a valid JSON object with these keys:

{
  "faithfulness": 0.0,
  "answer_relevancy": 0.0,
  "answer_correctness": 0.0,
  "context_precision": 0.0,
  "context_recall": 0.0,
  "reason": "Short explanation"
}

All scores must be between 0.0 and 1.0.

Scoring guidance:

faithfulness:
How much of the generated answer is supported by the retrieved context?

answer_relevancy:
How directly does the answer address the question?

answer_correctness:
How factually correct is the answer compared with the reference answer?

context_precision:
How much of the retrieved context is useful for answering the question?

context_recall:
How much of the information needed for the reference answer is present
in the retrieved context?

For unanswerable questions, a correct abstention should receive a high
answer_correctness score. Do not penalize an answer for refusing to
invent information absent from the context.

Do not reward unsupported claims. Be conservative with scores.
"""

    METRIC_NAMES = (
        "faithfulness",
        "answer_relevancy",
        "answer_correctness",
        "context_precision",
        "context_recall",
    )

    def __init__(self, llm):
        self.llm = llm

    
    @staticmethod
    def _parse_response(raw_response: str) -> dict:
        """Extract and validate JSON returned by the judge."""

        if not raw_response or not raw_response.strip():
            raise ValueError("LLM judge returned an empty response")

        cleaned = raw_response.strip()

        # Remove Markdown code fences.
        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()

        try:
            result = json.loads(cleaned)

        except json.JSONDecodeError:
            # Try extracting JSON if the model added explanatory text.
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)

            if not match:
                raise ValueError(
                    "LLM judge returned no valid JSON object"
                )

            try:
                result = json.loads(match.group(0))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"LLM judge returned malformed JSON: {cleaned}"
                ) from exc

        if not isinstance(result, dict):
            raise ValueError("Judge output must be a JSON object")

        for metric in GenerationEvaluator.METRIC_NAMES:
            if metric not in result:
                raise ValueError(f"Missing judge metric: {metric}")

            score = result[metric]

            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError(f"Invalid score for {metric}")

            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"{metric} must be between 0.0 and 1.0"
                )

            result[metric] = float(score)

        result["reason"] = str(result.get("reason", ""))

        return result


    def evaluate(
        self,
        question: str,
        answer: str,
        context: str,
        reference_answer: str,
        is_answerable: bool = True,
    ) -> dict:
        """Evaluate one generated answer."""

        if not question.strip():
            raise ValueError("Question cannot be empty")

        if not answer.strip():
            raise ValueError("Answer cannot be empty")

        if not reference_answer.strip():
            raise ValueError("Reference answer cannot be empty")

        user_prompt = f"""
QUESTION:
{question}

REFERENCE ANSWER:
{reference_answer}

IS THE QUESTION ANSWERABLE FROM THE DOCUMENTS?
{is_answerable}

RETRIEVED CONTEXT:
{context if context.strip() else "[No context retrieved]"}

GENERATED ANSWER:
{answer}

Evaluate the generated answer and return the requested JSON.
"""

        raw_response = self.llm.generate(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.1,
            max_tokens=2048,
        )

        return self._parse_response(raw_response)
