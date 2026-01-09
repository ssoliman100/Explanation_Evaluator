import re
import time
import requests
from typing import Optional
import groq
from groq import Groq
from src.config import OPENAI_API_KEY, OPENAI_MODEL, REQUEST_TIMEOUT, MAX_RETRIES, RETRY_DELAY, GROQ_API_KEY, GROQ_MODEL

from src.config import (
    REQUEST_TIMEOUT,
    MAX_RETRIES,
    RETRY_DELAY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
)

# ---------- Gemini helpers ----------

def read_gemini_api_key():
    with open("Gemini_Key.txt", "r", encoding="utf-8") as f:
        return f.read().strip()


class ModelInterface:
    """
    Supports ONLY:
    - Gemini (REST)
    - Groq (SDK)

    GPT / OpenAI is completely removed.
    """

    def __init__(self, api_key: Optional[str] = None, model: str = OPENAI_MODEL, groq_api_key: Optional[str] = None, groq_model: str = None):
        self.model = model.lower()
        self.groq_api_key = groq_api_key or GROQ_API_KEY
        self.groq_model = groq_model or GROQ_MODEL
        self.groq_client = Groq(api_key=self.groq_api_key)
        if self.model.startswith("gemini"):
            self.provider = "gemini"
            self.api_key = read_gemini_api_key()
            self.api_url = (
                f"https://generativelanguage.googleapis.com/v1/models/"
                f"{self.model}:generateContent?key={self.api_key}"
            )

        elif self.model.startswith("llama") or self.model.startswith("mixtral"):
            self.provider = "groq"
            self.groq_client = Groq(api_key=GROQ_API_KEY)

        else:
            raise ValueError(
                f"Unsupported model '{model}'. "
                f"Use gemini-pro, llama3-70b, mixtral-8x7b, etc."
            )
        
    # ---------- Main inference ----------

    def get_explanation(self, question: str) -> str:
        # prompt = (
        #     f"Answer this question and explain your reasoning step by step:\n"
        #     f"{question}\n\n"
        #     "End with: The short answer is: <final_answer>"
        # )
        prompt = (
            f"What you think about this claim:\n"
            f"{question}\n\n"
            "Is it supported, refuted, or not enough information? Provide step by step reasoning for your answer including all evidences support your answer. End with: The short answer is: <final_answer>"
        )

        if self.provider == "gemini":
            return self._call_gemini(prompt)

        elif self.provider == "groq":
            return self._call_groq(prompt)

    # ---------- Gemini ----------

    def _call_gemini(self, prompt: str) -> str:
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}]
                }
            ]
        }

        for attempt in range(MAX_RETRIES):
            try:
                r = requests.post(
                    self.api_url,
                    json=payload,
                    timeout=REQUEST_TIMEOUT,
                )
                r.raise_for_status()
                data = r.json()
                return data["candidates"][0]["content"]["parts"][0]["text"].strip()

            except Exception as e:
                if attempt == MAX_RETRIES - 1:
                    print(f"Gemini API error: {e}")
                    return ""
                time.sleep(RETRY_DELAY)

    # ---------- Groq ----------

    def _call_groq(self, prompt: str) -> str:
        response = self.groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500,
            timeout=REQUEST_TIMEOUT,
        )
        return response.choices[0].message.content.strip()

    # ---------- Answer extraction ----------

    def extract_answer(self, response: str) -> str:
        sentences = re.split(r"[.!?\n]+", response)
        for s in reversed(sentences):
            match = re.search(r"short answer is\s*:\s*(.+)", s, re.I)
            if match:
                return match.group(1).strip()
        return ""
    def get_groq_explanation(self, question: str) -> str:
            """Get explanation for a given question using Groq."""
            # prompt = (
            #     f"Answer this question and explain your reasoning step by step: {question}\n"
            #     "After your explanation, end your response with a single sentence in the format: 'The short answer is: <final_answer>'"
            # )
            prompt = (
            f"What you think about this claim:\n"
            f"{question}\n\n"            "Is it supported, refuted, or not enough information? Provide step by step reasoning for your answer including all evidences support your answer. End with: The short answer is: <final_answer>"
            )
            response = self.groq_client.chat.completions.create(
                model=self.groq_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                timeout=REQUEST_TIMEOUT
            )
            return response.choices[0].message.content.strip()
