"""List models on the school Ollama server (ollama.kky.zcu.cz) and check which of them are VLMs.

Credentials come from env vars ZCU_OLLAMA_USER / ZCU_OLLAMA_PASS.
A model counts as a VLM if the server reports the 'vision' capability; those are then given a real image.
"""
import os

import truststore

truststore.inject_into_ssl()  # the server's cert chain verifies only against the Windows store, not certifi

import httpx  # noqa: E402
from ollama import Client

from paths import DATA

HOST = "https://ollama.kky.zcu.cz"


def client():
    return Client(host=HOST, auth=httpx.DigestAuth(os.environ["ZCU_OLLAMA_USER"], os.environ["ZCU_OLLAMA_PASS"]),
                  timeout=300)


if __name__ == "__main__":
    c = client()
    img = DATA / "images/LynxID2025/train/37/000f9ee1aad063a4485379ec06741251344f57ba0e8e6546dfc4c3b83f28c0db.jpg"
    vlms = []
    for m in sorted(c.list().models, key=lambda m: m.model):
        try:
            caps = c.show(m.model).capabilities or []
        except Exception as e:
            caps = [f"show failed: {e!r}"[:60]]
        size = f"{m.size / 1e9:.1f} GB" if m.size else "?"
        print(f"{m.model:45s} {size:>8s}  {', '.join(caps)}", flush=True)
        if "vision" in caps:
            vlms.append(m.model)

    print("\nVLM test (what animal is in the image?):")
    for name in vlms:
        try:
            r = c.chat(model=name, messages=[{"role": "user", "content": "What animal is in this image? One sentence.",
                                              "images": [str(img)]}])
            print(f"{name}: {r.message.content.strip()}", flush=True)
        except Exception as e:
            print(f"{name}: FAIL {e!r}"[:200], flush=True)
