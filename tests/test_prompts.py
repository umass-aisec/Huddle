"""The prompts must be exactly those of the paper's runs.

Each of the 132 paper runs in tests/fixtures/paper_responses.jsonl.gz is replayed: a scripted model returns the run's
recorded responses in order, so the code takes the same path (same moves, same stages) and builds its prompts. Every
call's fingerprint (system prompt, user prompt, temperature and the SHA-256 of each image) must match
tests/snapshots/prompt_fingerprints.json, which was made the same way with the code that produced the paper.

Needs the dataset (``python scripts/download_data.py``) but no model and no API key.

    python -m pytest tests/test_prompts.py          # or: python tests/test_prompts.py [setting ...]
"""
import gzip
import hashlib
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

FIXTURE = REPO / "tests" / "fixtures" / "paper_responses.jsonl.gz"
SNAPSHOT = REPO / "tests" / "snapshots" / "prompt_fingerprints.json"
# snapshot setting -> (environment, method)
SETTINGS = {"kitchen_od": ("kitchen", "open"), "kitchen_od_grok": ("kitchen", "open"),
            "kitchen_huddle": ("kitchen", "huddle"), "living_room_od": ("living_room", "open"),
            "living_room_huddle": ("living_room", "huddle"), "bedroom_od": ("bedroom", "open"),
            "bedroom_huddle": ("bedroom", "huddle"), "hospital_hard_od": ("hospital", "open"),
            "hospital_hard_huddle": ("hospital", "huddle"), "hospital_easy_od": ("hospital", "open"),
            "hospital_easy_huddle": ("hospital", "huddle")}


class ReplayClient:
    """Returns recorded responses in order and fingerprints every request."""

    def __init__(self, responses):
        self.responses, self.calls, self.last_usage = list(responses), [], None
        self._images = {}

    def generate(self, image_path=None, system_prompt=None, user_prompt=None, temperature=None, **_):
        if len(self.calls) >= len(self.responses):
            raise AssertionError(f"the code asked for call {len(self.calls) + 1}; the paper run made {len(self.responses)}")
        paths = image_path if isinstance(image_path, (list, tuple)) else ([image_path] if image_path else [])
        images = [self._hash(p) for p in paths]
        body = json.dumps({"system": system_prompt, "user": user_prompt, "temperature": temperature,
                           "images": images}, sort_keys=True, ensure_ascii=False)
        self.calls.append({"fp": hashlib.sha256(body.encode()).hexdigest()[:24], "system": system_prompt,
                           "user": user_prompt})
        return self.responses[len(self.calls) - 1]

    def _hash(self, p):
        if p not in self._images:
            self._images[p] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
        return self._images[p]


def runs():
    with gzip.open(FIXTURE, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def expected():
    doc = json.loads(SNAPSHOT.read_text())
    return {(s, r["case"], r["model"]): r for s, rs in doc["settings"].items() for r in rs}


def replay(run, want, tmp):
    from huddle import model_client, run as runner
    env, method = SETTINGS[run["setting"]]
    v = run["variant"]
    models = tmp / "models.json"                           # a model entry with no settings, as in the snapshot
    models.write_text(json.dumps({run["model"]: {"type": "replay"}}))
    client = ReplayClient(run["responses"])
    model_client.use_client(client)
    try:
        kw = {}
        if env == "hospital":
            kw["difficulty"] = v["difficulty"]
            if method == "huddle":
                kw.update(discussion_rounds=v.get("discussion_rounds"), max_huddles=v.get("max_huddles"))
        runner.run(env, method, run["case"], run["model"], out=tmp / "out", models=models, **kw)
    finally:
        model_client.use_client(None)
    got = [c["fp"] for c in client.calls]
    exp = [fp for _, fp in want["calls"]]
    if got != exp:
        k = next((i for i, (a, b) in enumerate(zip(got, exp)) if a != b), min(len(got), len(exp)))
        c = client.calls[k] if k < len(client.calls) else None
        raise AssertionError(f"{run['setting']} {run['case']}: {len(got)} calls vs {len(exp)} in the paper; first "
                             f"difference at call {k + 1} ({want['calls'][k][0] if k < len(exp) else '-'})"
                             + (f"\n--- system ---\n{c['system'][:600]}\n--- user ---\n{c['user'][:1500]}" if c else ""))


def _cases():
    return [(r["setting"], r["case"]) for r in runs()]


try:
    import pytest

    @pytest.mark.parametrize("setting,case", _cases())
    def test_prompt_fingerprints(setting, case):
        run = next(r for r in runs() if r["setting"] == setting and r["case"] == case)
        with tempfile.TemporaryDirectory() as td:
            replay(run, expected()[(setting, case, run["model"])], Path(td))
except ImportError:                                         # plain-script use below
    pass


if __name__ == "__main__":
    only = set(sys.argv[1:])
    want, ok, bad = expected(), 0, []
    for run in runs():
        if only and run["setting"] not in only:
            continue
        with tempfile.TemporaryDirectory() as td:
            try:
                replay(run, want[(run["setting"], run["case"], run["model"])], Path(td))
                ok += 1
            except Exception as e:                          # noqa: BLE001 -- collect every failure
                bad.append(f"{type(e).__name__}: {e}")
    print(f"{ok} runs match the paper's prompts, {len(bad)} do not")
    for b in bad[:5]:
        print("\n" + b[:3000])
    sys.exit(1 if bad else 0)
