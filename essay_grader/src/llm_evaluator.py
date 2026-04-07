import json
import logging
import re
import subprocess

import ollama


def ensure_model_exists(model_name="llama3"):
    """Check if the model exists, pull if not."""
    try:
        ollama.show(model_name)
    except ollama.ResponseError as e:
        if e.status_code == 404:
            logging.info(f"Model '{model_name}' not found. Pulling...")
            subprocess.run(["ollama", "pull", model_name], check=True)
        else:
            raise e
    except (ConnectionError, Exception) as e:
        # Re-raise connection errors to be handled by the caller
        logging.error(f"Ollama connection error in ensure_model_exists: {e}")
        raise ConnectionError("Could not connect to Ollama server. Is it running?") from e


def extract_json(text):
    try:
        # Try finding the first '{' and last '}'
        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end != -1 and end > start:
            json_str = text[start:end+1]
            return json.loads(json_str)
        # Fallback to direct load
        return json.loads(text)
    except Exception as e:
        logging.warning(f"JSON extraction failed: {e}")
        return None


def evaluate_essay_llm(topic, essay):
    model = "llama3"
    prompt = f"""
You are an automated essay evaluator.

Return ONLY valid JSON in this exact format:
{{
  "relevance": integer (0-4),
  "depth": integer (0-5),
  "structure": integer (0-4),
  "language": integer (0-4),
  "critical": integer (0-3),
  "feedback": "short paragraph"
}}

Rules:
- Do NOT add any extra text
- Do NOT explain anything
- Output must be pure JSON only

Essay Topic:
{topic}

Essay:
{essay}
"""

    try:
        ensure_model_exists(model)
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={
                "temperature": 0.2,
                "num_predict": 500
            }
        )
    except (ConnectionError, Exception) as e:
        logging.error(f"Ollama evaluation failed: {e}")
        return {
            "success": False,
            "error": "OLLAMA_CONNECTION_ERROR",
            "message": "Failed to connect to Ollama. Please ensure the Ollama desktop app is running.",
            "relevance": None,
            "depth": None,
            "structure": None,
            "language": None,
            "critical": None,
            "feedback": "Connection to AI service failed. Please check if Ollama is running."
        }

    response_text = response.get("message", {}).get("content", "")
    print("RAW LLM OUTPUT:", response_text)
    logging.info("LLM raw output: %s", response_text)

    parsed = extract_json(response_text)

    if not parsed:
        print("LLM parsing failed:", response_text)
        return {
            "success": False,
            "relevance": None,
            "depth": None,
            "structure": None,
            "language": None,
            "critical": None,
            "feedback": response_text
        }

    result = {
        "success": True,
        "raw": response_text,
        "feedback": str(parsed.get("feedback", "")).strip() or response_text,
        "relevance": parsed.get("relevance"),
        "depth": parsed.get("depth"),
        "structure": parsed.get("structure"),
        "language": parsed.get("language"),
        "critical": parsed.get("critical"),
    }

    # Enforce numeric types and boundaries if present
    for key in ["relevance", "depth", "structure", "language", "critical"]:
        if result[key] is not None:
            try:
                val = int(result[key])
                # clamp based on rubric if needed, but the prompt should handle it
                result[key] = val
            except (ValueError, TypeError):
                result[key] = None

    return result