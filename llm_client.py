"""
llm_client.py

One small function that sends a chat request to Gemini and returns the
reply text. Both sentiment.py and explain.py go through here.

Gemini speaks the OpenAI chat format, so this posts to the OpenAI style
/chat/completions endpoint with the standard library only. No extra pip
install. To point at OpenAI or another compatible provider instead,
change BASE_URL (or set LLM_BASE_URL) and the model name.
"""

import json
import os
import ssl
import time
import urllib.error
import urllib.request

def _load_dotenv():
    """
    Read KEY=value lines from a .env file next to this script into the
    environment, so the API key does not have to be exported in every
    new terminal. Anything already set in the environment wins. .env is
    in .gitignore, so the key never gets committed.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


_load_dotenv()

BASE_URL = os.environ.get(
    "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

# the free tier allows roughly 15 requests a minute, so space calls out
MIN_SECONDS_BETWEEN_CALLS = 4.2
_last_call = [0.0]


def _ssl_context():
    """
    python.org builds on macOS ship without root certificates until you
    run 'Install Certificates.command', and every HTTPS call fails with
    CERTIFICATE_VERIFY_FAILED. Use certifi's bundle when it is there.
    """
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


_SSL = _ssl_context()


class LLMError(Exception):
    """Anything that went wrong talking to the API."""


def get_key(api_key=None):
    """The key passed in, else GEMINI_API_KEY, else None."""
    key = api_key or os.environ.get("GEMINI_API_KEY", "")
    return key.strip() or None


def chat(prompt, api_key, temperature=0.0, max_tokens=400, timeout=30,
         retries=2):
    """
    Send one user message, return the reply text.

    Raises LLMError on any failure, after retrying rate limits and
    server errors a couple of times. Callers catch it and fall back to
    offline behaviour, so an API problem never ends the run.
    """
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode("utf-8")

    url = BASE_URL.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json",
               "Authorization": f"Bearer {api_key}"}

    last_err = None
    for attempt in range(retries + 1):
        wait = MIN_SECONDS_BETWEEN_CALLS - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()

        req = urllib.request.Request(url, data=body, headers=headers,
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout,
                                        context=_SSL) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"]
            if not text:
                raise LLMError("empty reply")
            return text
        except urllib.error.HTTPError as e:
            last_err = LLMError(f"HTTP {e.code}")
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(10 * (attempt + 1))   # back off, then try again
                continue
            raise last_err
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError,
                TypeError, ValueError) as e:
            last_err = LLMError(f"{type(e).__name__}: {e}")
            if attempt < retries:
                time.sleep(3)
                continue
            raise last_err
    raise last_err or LLMError("unknown failure")
