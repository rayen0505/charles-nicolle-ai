import json
import re

import ollama


MODEL_NAME = "medgemma1.5:latest"
LEADING_REASONING = re.compile(r"^(?:<unused94>.*?<unused95>|<think>.*?</think>)", re.DOTALL)
REASONING_MARKERS = ("<unused94>", "<unused95>", "<think>", "</think>")
COMPARISON_PROMPT = (
    "Prior chest X-ray (older): [img]\nCurrent chest X-ray (newer): [img]\n\n"
    "Compare the current chest X-ray with the prior chest X-ray of the same patient. "
    "Describe potential changes in visible findings in a brief prose draft for physician review. "
    "Distinguish possible improvement, worsening, stability, and new findings as applicable. "
    "State uncertainty and how differences in projection or image quality might affect the comparison. "
    "Avoid definitive diagnoses or claims about disease progression. "
    "Return a JSON object with a comparison field containing the prose draft."
)
SAME_DATE_COMPARISON_PROMPT = (
    "Chest X-ray A: [img]\nChest X-ray B: [img]\n\n"
    "These images are from the same patient and have the same recorded examination date. "
    "Their acquisition order is unknown. Describe only visible similarities and differences, "
    "including uncertainty due to projection or image quality. Do not infer chronology, "
    "improvement, worsening, or disease progression. Return a JSON object with a comparison "
    "field containing a brief prose draft for physician review."
)
COMPARISON_FORMAT = {
    "type": "object",
    "properties": {"comparison": {"type": "string"}},
    "required": ["comparison"],
    "additionalProperties": False,
}


def describe_xray(client: ollama.Client, image_bytes: bytes) -> str:
    """Send a workshop image to MedGemma and return its response text."""
    prompt = (
        "Describe the visible features of this chest X-ray for an "
        "academic exercise. Mention any uncertainty in your observations."
    )
    return _chat_with_image(client.chat, image_bytes, prompt)


def analyze_xray(image_bytes: bytes) -> str:
    """Generate an X-ray draft for physician review."""
    prompt = (
        "Describe potential findings visible in this chest X-ray. "
        "State any uncertainty and image limitations. Do not make definitive diagnoses."
    )
    return _chat_with_image(ollama.chat, image_bytes, prompt).strip()


def compare_xrays(previous_image: bytes, current_image: bytes, *, same_date: bool = False) -> str:
    """Compare chronologically ordered images, or use neutral labels when the date is shared."""
    prompt = SAME_DATE_COMPARISON_PROMPT if same_date else COMPARISON_PROMPT
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt, "images": [previous_image, current_image]}],
        format=COMPARISON_FORMAT,
        options={"temperature": 0, "num_predict": 1024},
    )
    return comparison_text(response.message.content or "")


def comparison_text(text: str) -> str:
    """Read only the final comparison field from Ollama's structured response."""
    try:
        comparison = json.loads(text)["comparison"]
    except (ValueError, TypeError, KeyError):
        return ""
    if not isinstance(comparison, str) or any(
        marker in comparison for marker in REASONING_MARKERS
    ):
        return ""
    return comparison.strip()


def _chat_with_image(chat, image_bytes: bytes, prompt: str) -> str:
    response = chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt, "images": [image_bytes]}],
    )
    return response.message.content or ""
