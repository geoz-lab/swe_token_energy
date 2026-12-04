"""Use provider-native token counters with the same text-only task harness."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def post_json(url, headers, payload, *, timeout=55):
    request = Request(url, data=json.dumps(payload).encode(),
                      headers={**headers, "Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as err:
        raise RuntimeError(f"{url} returned HTTP {err.code}") from None
    except (URLError, TimeoutError, ValueError) as err:
        cause = err.reason if isinstance(err, URLError) and isinstance(err.reason, BaseException) else err
        raise RuntimeError(f"{url} did not return a usable response ({type(cause).__name__})") from None


def native_counts(input_tokens, output_tokens, cache_read, cache_write, thinking, visible=None):
    if type(input_tokens) is not int or input_tokens <= 0 or type(output_tokens) is not int or output_tokens < 0:
        raise ValueError("Invalid native token totals")
    for value, maximum in ((cache_read, input_tokens), (cache_write, input_tokens),
                           (thinking, output_tokens), (visible, output_tokens)):
        if value is not None and (type(value) is not int or not 0 <= value <= maximum):
            raise ValueError("Invalid native token component")
    if (cache_read or 0) + (cache_write or 0) > input_tokens:
        raise ValueError("Cache read and write counts exceed input")
    if visible is not None and thinking is not None and visible + thinking != output_tokens:
        raise ValueError("Generated-token components do not reconcile")
    return {"input_tokens": input_tokens, "cached_input_tokens": cache_read,
            "cache_write_input_tokens": cache_write, "generated_tokens": output_tokens,
            "candidate_tokens": visible, "thinking_tokens": thinking}


class GeminiEndpoint:
    def __init__(self, model, key, *, generation_timeout=150):
        self.model = model
        self.generation_timeout = generation_timeout
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
        self.headers = {"x-goog-api-key": key}

    def request(self, system, messages, output_budget):
        return {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "model" if m["role"] == "assistant" else "user",
                              "parts": [{"text": m["content"]}]} for m in messages],
                "generationConfig": {"candidateCount": 1, "maxOutputTokens": output_budget,
                                     "thinkingConfig": {"thinkingLevel": "medium"}}}

    def count(self, payload):
        request = {"generateContentRequest": {"model": f"models/{self.model}", **payload}}
        return post_json(self.url + ":countTokens", self.headers, request)["totalTokens"]

    def generate(self, payload):
        result = post_json(self.url + ":generateContent", self.headers, payload, timeout=self.generation_timeout)
        return self.decode(result)

    def decode(self, result):
        usage = result["usageMetadata"]
        candidate = (result.get("candidates") or [{}])[0]
        text = "".join(part.get("text", "") for part in candidate.get("content", {}).get("parts", [])
                       if not part.get("thought", False))
        counts = native_counts(usage["promptTokenCount"], usage["totalTokenCount"] - usage["promptTokenCount"],
                               usage.get("cachedContentTokenCount"), None, usage.get("thoughtsTokenCount"),
                               usage.get("candidatesTokenCount"))
        return result.get("modelVersion"), candidate.get("finishReason"), text, usage, counts


class OpenAIEndpoint:
    url = "https://api.openai.com/v1/responses"

    def __init__(self, model, key):
        self.model = model
        self.headers = {"Authorization": f"Bearer {key}"}

    def request(self, system, messages, output_budget):
        return {"model": self.model, "instructions": system, "input": messages,
                "max_output_tokens": output_budget, "reasoning": {"effort": "medium"}, "store": False}

    def count(self, payload):
        count_request = {field: payload[field] for field in ("model", "instructions", "input")}
        return post_json(self.url + "/input_tokens", self.headers, count_request)["input_tokens"]

    def generate(self, payload):
        result = post_json(self.url, self.headers, payload)
        return self.decode(result)

    def decode(self, result):
        usage = result["usage"]
        text = "".join(part["text"] for item in result.get("output", [])
                       if item["type"] == "message" for part in item["content"] if part["type"] == "output_text")
        input_details = usage.get("input_tokens_details") or {}
        output_details = usage.get("output_tokens_details") or {}
        if usage["total_tokens"] != usage["input_tokens"] + usage["output_tokens"]:
            raise ValueError("OpenAI native token totals do not reconcile")
        counts = native_counts(usage["input_tokens"], usage["output_tokens"], input_details.get("cached_tokens"),
                               input_details.get("cache_write_tokens"), output_details.get("reasoning_tokens"))
        return result.get("model"), result.get("status"), text, usage, counts


class AnthropicEndpoint:
    url = "https://api.anthropic.com/v1/messages"

    def __init__(self, model, key, *, generation_timeout=55):
        self.model = model
        self.generation_timeout = generation_timeout
        self.headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}

    def request(self, system, messages, output_budget):
        return {"model": self.model, "system": system, "messages": messages, "max_tokens": output_budget,
                "thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"}}

    def count(self, payload):
        count_request = {field: value for field, value in payload.items() if field != "max_tokens"}
        return post_json(self.url + "/count_tokens", self.headers, count_request)["input_tokens"]

    def generate(self, payload):
        result = post_json(self.url, self.headers, payload, timeout=self.generation_timeout)
        return self.decode(result)

    def decode(self, result):
        usage = result["usage"]
        text = "".join(part["text"] for part in result["content"] if part["type"] == "text")
        reused = usage.get("cache_read_input_tokens")
        written = usage.get("cache_creation_input_tokens")
        thinking = (usage.get("output_tokens_details") or {}).get("thinking_tokens")
        counts = native_counts(usage["input_tokens"] + (reused or 0) + (written or 0),
                               usage["output_tokens"], reused, written, thinking)
        return result.get("model"), result.get("stop_reason"), text, usage, counts
