import re
import openai
from openai import OpenAI
# import groq
# from groq import Groq
import requests
from typing import Optional
from src.config import OPENAI_API_KEY, OPENAI_MODEL, REQUEST_TIMEOUT

class ModelInterface:
    """Interface for interacting with local OpenAI replacement model."""

    def __init__(self, api_key: Optional[str] = None, model: str = OPENAI_MODEL):
        """Initialize the ModelInterface with local OpenAI replacement."""
        self.api_key = api_key or OPENAI_API_KEY
        self.model = model

        # Use local model instead of OpenAI cloud API
        # Point to your local server URL
        self.client = OpenAI(
            api_key="dummy",  # API key not required for local
            base_url="http://127.0.0.1:1234/v1"
        )

        # # Groq client commented out
        # self.groq_api_key = groq_api_key or GROQ_API_KEY
        # self.groq_model = groq_model or GROQ_MODEL
        # self.groq_client = Groq(api_key=self.groq_api_key)

    def get_explanation(self, question: str) -> str:
        """Get explanation for a given question using local model."""
        prompt = (
            f"Answer this question and explain your reasoning step by step: {question}\n"
            "After your explanation, end your response with a single sentence in the format: 'The short answer is: <final_answer>'"
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500,
            timeout=REQUEST_TIMEOUT
        )
        return response.choices[0].message.content.strip()

    # # Groq function commented out
    # def get_groq_explanation(self, question: str) -> str:
    #     """Get explanation for a given question using Groq."""
    #     prompt = (
    #         f"Answer this math question and explain your reasoning step by step: {question}\n"
    #         "After your explanation, end your response with a single sentence in the format: 'The short answer is: <final_answer>'"
    #     )
    #     response = self.groq_client.chat.completions.create(
    #         model=self.groq_model,
    #         messages=[{"role": "user", "content": prompt}],
    #         max_tokens=500,
    #         timeout=REQUEST_TIMEOUT
    #     )
    #     return response.choices[0].message.content.strip()

    def extract_answer(self, response: str) -> str:
        """Extract the short answer from the last sentence in the response using the pattern 'The short answer is: <final_answer>'."""
        if isinstance(response, bytes):
            response = response.decode('utf-8', errors='replace')
        sentences = re.split(r'[.!?\n]+', response)
        for sentence in reversed(sentences):
            sentence = sentence.strip()
            if not sentence:
                continue
            match = re.search(r'the short answer is\s*:\s*(.+)', sentence, re.IGNORECASE)
            if match:
                short_answer = match.group(1).strip()
                if '=' in short_answer:
                    short_answer = short_answer.split('=')[-1].strip()
                short_answer = short_answer.replace('âˆš', '√') \
                                           .replace('âˆ’', '−') \
                                           .replace('â‰ˆ', '≈') \
                                           .replace('â‰¤', '≤') \
                                           .replace('â‰¥', '≥')
                return short_answer
        return ""
