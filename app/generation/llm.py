import logging
import os
import time
from pathlib import Path

from google import genai
from google.genai import errors
from dotenv import load_dotenv

# Explicitly resolve .env from the project root
ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=ENV_PATH)

DEFAULT_MODEL = "gemini-3.1-flash-lite"

logger = logging.getLogger(__name__)


class GeminiLLM:
    """
    Wrapper around the Gemini API.

    Handles temporary provider failures with retries
    and converts persistent failures into application-level
    RuntimeErrors.
    """

    def __init__(
        self,
        model: str | None = None,
        max_retries: int = 2,
    ):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY environment variable is not set."
            )

        self.client = genai.Client(api_key=api_key)
        self.model = model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
        self.max_retries = max_retries

    def generate(self, prompt: str) -> str:

        for attempt in range(self.max_retries + 1):

            try:

                logger.info(
                    "Sending request to Gemini | attempt=%d",
                    attempt + 1,
                )

                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                )

                if not response.text:
                    raise RuntimeError(
                        "Gemini returned an empty response."
                    )

                logger.info(
                    "Gemini response received successfully"
                )

                return response.text

            except errors.ServerError as error:

                logger.warning(
                    "Gemini server error | attempt=%d | error=%s",
                    attempt + 1,
                    error,
                )

                if attempt >= self.max_retries:
                    raise RuntimeError(
                        "The AI service is temporarily unavailable. "
                        "Please try again later."
                    ) from error

                wait_time = 2 ** attempt

                time.sleep(wait_time)

            except Exception as error:

                logger.exception(
                    "Unexpected Gemini error"
                )

                raise RuntimeError(
                    "The AI service could not process the request."
                ) from error

        raise RuntimeError(
            "The AI service could not process the request."
        )