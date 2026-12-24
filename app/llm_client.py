# app/llm_client.py
import os
from typing import Iterator
from google import genai
from openai import OpenAI

class LLMClient:
    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "gemini").lower()
        if self.provider == "gemini":
            self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
            self.model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        elif self.provider == "openai":
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        else:
            raise ValueError(f"Unsupported LLM_PROVIDER: {self.provider}")

    def generate(self, prompt: str) -> str:
        """Standard non-streaming call (used for query rewriting & verification)."""
        if self.provider == "gemini":
            resp = self.client.models.generate_content(model=self.model, contents=prompt)
            return resp.text
        else:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}]
            )
            return resp.choices[0].message.content

    def stream(self, prompt: str) -> Iterator[str]:
        """Streaming call (yields tokens one by one like ChatGPT/Gemini)."""
        if self.provider == "gemini":
            for chunk in self.client.models.generate_content_stream(model=self.model, contents=prompt):
                if chunk.text:
                    yield chunk.text
        else:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                stream=True
            )
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content