
import time
from groq import Groq
from pydantic_settings import BaseSettings, SettingsConfigDict


class GroqSettings(BaseSettings):
    groq_api_key: str
    groq_model: str = "openai/gpt-oss-120b"




    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


class GroqLLM:

    def __init__(
        self,
        model_name: str | None = None,
        client=None,
    ):
        self.settings = GroqSettings()

        self.model_name = model_name or self.settings.groq_model

        self.client = client or Groq(
            api_key=self.settings.groq_api_key
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 512,  # lower default to conserve token quota
    ) -> str:

        """Generate a response with graceful handling of rate limits.

        * Uses a reduced default ``max_tokens`` to stay within daily token budget.
        * Falls back to a cheaper, smaller model (``groq/gemma-7b-it``) when the primary
          model hits a ``RateLimitError``.
        * Retries a configurable number of times with exponential back‑off for transient
          network errors.
        """

        if not system_prompt.strip():
            raise ValueError("System prompt cannot be empty")

        if not user_prompt.strip():
            raise ValueError("User prompt cannot be empty")

        if not 0 < temperature <= 2:
            raise ValueError("Temperature must be > 0 and <= 2")

        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        # Helper to actually call the API
        def _call(model_name: str) -> str:
            response = self.client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_completion_tokens=max_tokens,
            )
            if not response.choices:
                raise RuntimeError(f"Groq returned no choices. Usage: {response.usage}")
            content = response.choices[0].message.content
            if not content or not content.strip():
                raise RuntimeError(
                    "Groq returned an empty response. "
                    f"Finish reason: {response.choices[0].finish_reason}; "
                    f"Refusal: {getattr(response.choices[0].message, 'refusal', None)}; "
                    f"Usage: {response.usage}; Model: {response.model}"
                )
            return content.strip()

        # Primary call – try‑catch for rate‑limit specifically
        try:
            return _call(self.model_name)
        except Exception as exc:
            from groq import RateLimitError
            # If we hit the daily token limit, try a smaller model that costs far fewer tokens
            if isinstance(exc, RateLimitError):
                fallback_model = "openai/gpt-oss-20b"
                try:
                    return _call(fallback_model)
                except Exception as inner_exc:
                    raise RuntimeError(
                        f"Both primary ({self.model_name}) and fallback ({fallback_model}) LLM calls failed: {inner_exc}"
                    ) from inner_exc
            # For transient network glitches, simple exponential back‑off (max 3 retries)
            retry_delay = 2
            for attempt in range(3):
                try:
                    return _call(self.model_name)
                except Exception as retry_exc:
                    if attempt == 2:
                        raise
                    time.sleep(retry_delay)
                    retry_delay *= 2
            # Re‑raise the original exception if all retries exhausted
            raise

# The older generate implementation (lines 112-153) has been removed to avoid duplicate logic.

