"""Readiness check shared by the terminal and sandbox clients."""
import http.client
import json

from assistant import desk

HOST = "127.0.0.1"
PORT = 18000
URL = f"http://{HOST}:{PORT}/v1"
MODEL = "clusterforge-qwen"


def check():
    try:
        with desk.LOCAL.open(URL + "/models", timeout=5) as response:
            models = json.load(response)["data"]
            if any(item.get("id") == MODEL for item in models):
                return
    except (OSError, ValueError, TypeError, AttributeError, KeyError, http.client.HTTPException) as error:
        raise ValueError("vLLM unavailable. Check ./lab result JOB_ID and ./lab vllm connect.") from error
    raise ValueError(f"Expected {MODEL} on {URL}. Check the job and tunnel.")


if __name__ == "__main__":
    try:
        check()
    except ValueError as error:
        raise SystemExit(str(error))
    print(f"Ready: {MODEL} at {URL}")
