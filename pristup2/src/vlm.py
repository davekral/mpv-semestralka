"""Calling Claude as a VLM through the Claude Code CLI (`claude -p`), i.e. on the Claude subscription, no API key."""
import json
import shutil
import subprocess

from paths import DATA, ROOT

CLAUDE = shutil.which("claude")

SPECIES_HINT = {
    "lynx": "Compare the spot / rosette pattern of the coat (flanks, legs) and facial markings.",
    "salamander": "Compare the pattern of yellow/orange spots on the dorsal side (head, back, tail).",
    "loggerhead turtle": "Compare the shape and layout of the scales (scutes) on the head / face.",
    "texas horned lizard": "Compare the pattern of dark blotches and scales on the back and head.",
}


def ask(prompt, schema, model="opus", effort=None, timeout=600):
    """Run one headless Claude Code call that may only use the Read tool.

    Returns (parsed JSON answer, cost); with schema=None the answer is the plain text response.
    """
    cmd = [CLAUDE, "-p", "--model", model, "--output-format", "json",
           "--tools", "Read", "--allowedTools", "Read", "--add-dir", str(DATA),
           "--no-session-persistence", "--disable-slash-commands", "--strict-mcp-config"]
    if schema is not None:
        cmd += ["--json-schema", json.dumps(schema)]
    if effort:
        cmd += ["--effort", effort]
    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                       timeout=timeout, cwd=ROOT)
    out = json.loads(r.stdout)
    if out.get("is_error"):
        raise RuntimeError(out.get("result") or r.stderr)
    if schema is None:
        return out["result"], out.get("total_cost_usd")
    ans = out.get("structured_output")
    if ans is None:
        ans = json.loads(out["result"])
    return ans, out.get("total_cost_usd")
