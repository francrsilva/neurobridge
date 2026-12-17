"""Generate the portable offline demo or a local-only validation replay."""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def synthetic_payload() -> dict[str, Any]:
    subjects = ["demo-A", "demo-B", "demo-C", "demo-D"]
    trials = []
    for group, subject in enumerate(subjects):
        for i in range(24):
            label = (i // 3 + group) % 2
            confidence = (55 + (i * 13 + group * 7) % 44) / 100
            correct = (i + group) % (8 - group) != 0
            prediction = label if correct else 1 - label
            trials.append([subject, f"synthetic-{i + 1:02d}", label,
                           confidence if prediction else round(1 - confidence, 2)])
    return dict(mode="synthetic", subjects=subjects, trials=trials)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validation_payload(
    report: dict[str, Any], comparison: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    results = report["results"]
    if (report["mode"] != "offline_published_4s_validation"
            or report["input_shape"] != [58, 1000] or report["sfreq_hz"] != 250
            or results[0]["policy"] != "always_act"
            or comparison["mode"] != "exploratory_4s_validation_loso"):
        raise ValueError("Expected the audited four-second validation reports.")
    artifacts = report["artifact_sha256"]
    for key in ("checkpoint", "preprocessor", "splits"):
        if (re.fullmatch(r"[a-f0-9]{64}", artifacts[key]) is None
                or comparison["artifacts"][key] != artifacts[key]):
            raise ValueError(f"Audit fingerprint does not match: {key}")
    subjects = sorted(report["validation_subjects"])
    if (not subjects or len(subjects) != len(set(subjects))
            or set(subjects) != set(comparison["folds"])
            or any(re.fullmatch(r"sub-\d{3}", s) is None for s in subjects)):
        raise ValueError("Validation participant IDs do not match.")
    seen = set()
    trials = []
    for row in results[0]["trials"]:
        subject, key, label, prob = (row["subject"], row["trial_id"], row["label"], row["p_right"])
        if (subject not in subjects or re.fullmatch(r"session-\d+:trial-\d+", key) is None
                or type(label) is not int or label not in (0, 1)
                or type(prob) not in (int, float) or not math.isfinite(prob)
                or not 0 <= prob <= 1 or (subject, key) in seen):
            raise ValueError("Invalid or duplicate validation trial.")
        seen.add((subject, key))
        trials.append([subject, key, label, prob])
    if {r[0] for r in trials} != set(subjects):
        raise ValueError("Some validation participants have no trials.")
    def policy_pair(target: str, method: str) -> tuple[dict, dict]:
        a, b = (comparison["aggregate"][target][method][p] for p in ("confidence", "signal_gate"))
        for row in (a, b):
            n, k, w = (row[key] for key in ("trials", "commands", "wrong"))
            if n != len(trials) or not 0 <= w <= k <= n or k == 0:
                raise ValueError("Comparison counts do not match the validation report.")
            if not (math.isclose(row["coverage"], k/n) and math.isclose(row["error"], w/k)):
                raise ValueError("Comparison rates do not match their counts.")
        return a, b

    matched = []
    for target in ("0.5", "0.67", "0.8"):
        a, b = policy_pair(target, "exact_rank")
        if a["commands"] != b["commands"]:
            raise ValueError("Retrospective coverage is not matched.")
        matched.append([float(target), a["error"], b["error"]])
    a, b = policy_pair("0.67", "train_calibrated")
    return (dict(mode="validation", subjects=subjects, trials=trials,
                 checkpoint=artifacts["checkpoint"]),
            dict(matched=matched, heldOut67=[a["coverage"], a["error"], b["coverage"], b["error"]]))


def encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def render(data: dict[str, Any], study: dict[str, Any] | None = None) -> str:
    template = (HERE / "replay.template.html").read_text(encoding="utf-8")
    if (data["mode"] == "synthetic") != (study is None):
        raise ValueError("Synthetic replays must not embed real analysis.")
    for marker, payload in (("__DEMO_DATA__", data), ("__POLICY_STUDY__", study)):
        if template.count(marker) != 1:
            raise ValueError(f"Missing or duplicate template marker: {marker}")
        template = template.replace(marker, encode(payload), 1)
    return template


def outside_checkout(path: Path) -> Path:
    path = path.resolve()
    if path.is_relative_to(REPO):
        raise ValueError("Keep all real validation files outside the Git checkout.")
    return path


def main(args: list[str]) -> None:
    public = HERE / "index.html"
    if args in ([], ["check"]):
        html = render(synthetic_payload())
        if args == ["check"]:
            if public.read_bytes() != html.encode():
                raise SystemExit("Synthetic demo is stale. Run python demo/build.py.")
            print("Synthetic demo matches the checked-in build.")
        else:
            public.write_bytes(html.encode())
            print(f"Built {public.name} from synthetic examples.")
    elif len(args) == 4 and args[0] == "private":
        report_path, comparison_path, out = [outside_checkout(Path(p)) for p in args[1:]]
        if out.suffix.lower() != ".html":
            raise ValueError("Use an .html filename for the private replay.")
        data, study = validation_payload(read_json(report_path), read_json(comparison_path))
        with out.open("xb") as file:
            file.write(render(data, study).encode())
        print(f"Built {out.name} from {len(data['trials'])} local validation trials.")
    else:
        raise SystemExit("Usage: python demo/build.py [check | private REPORT COMPARISON OUTPUT.html]")


if __name__ == "__main__":
    main(sys.argv[1:])
