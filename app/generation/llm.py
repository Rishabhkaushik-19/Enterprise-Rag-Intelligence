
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
        max_tokens: int = 2048,
    ) -> str:

        if not system_prompt.strip():
            raise ValueError("System prompt cannot be empty")

        if not user_prompt.strip():
            raise ValueError("User prompt cannot be empty")

        if not 0 < temperature <= 2:
            raise ValueError("Temperature must be > 0 and <= 2")

        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_completion_tokens=max_tokens,
        )

        if not response.choices:
            raise RuntimeError(
                f"Groq returned no choices. Usage: {response.usage}"
            )

        choice = response.choices[0]
        message = choice.message
        content = message.content

        if not content or not content.strip():
            raise RuntimeError(
                "Groq returned an empty response. "
                f"Finish reason: {choice.finish_reason}; "
                f"Refusal: {getattr(message, 'refusal', None)}; "
                f"Usage: {response.usage}; "
                f"Model: {response.model}"
            )

        return content.strip()
