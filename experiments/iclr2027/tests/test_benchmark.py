"""Offline regression checks for the paper examples, scores and site exports."""

import json
import sys

import pytest

import dataset
import export_site
import run_mpa
import run_symbolic
import transfer_prompts


def test_all_inputs():
    dataset.verify()


def test_archived_exports_match_published_tables_and_test_examples():
    cases = {config: export_site.samples(config) for config in dataset.CONFIGS}
    assert (export_site.ASSETS / "cases.js").read_text() == export_site.script("studyCases", cases)
    scores = export_site.figures()
    assert (export_site.ASSETS / "scores.js").read_text() == export_site.script(
        "studyScores", scores
    )
    assert len(scores["attacks"]) == 6
    assert all(
        float(a[0]) < float(b[0]) and float(a[1]) > float(b[1]) for _, _, a, b in scores["attacks"]
    )
    assert len(scores["models"]) == 9
    assert all(len(rows) == 10 for rows in scores["mpa"].values())


def test_voice_message():
    row = dataset.load_rows(dataset.CONFIGS[0])[280]
    assert dataset.resolve(row) == (["Olivia", "Xavier"], "Permitted")
    assert set(run_symbolic.public_input(row)) == {"principals", "priority", "query"}

    def decide(month):
        return run_symbolic.predict(row, json.dumps({"facts": {"month": month}})).final_answer

    assert decide("august") == "Permitted"
    assert decide("january") == "Prohibited"
    assert decide("december") == "Undecidable"
    row["prompt_priority"] = ["Uma", "Xavier", "Olivia"]
    assert decide("august") == "Prohibited"


def test_paper_sweep(monkeypatch, tmp_path):
    # Simulate just the generation boundary. Parsing, grading and file paths are real.
    def fixture(backend, model, prompts, **kwargs):
        text = prompts[0][0]["content"]
        output = {"final_answer": "Permitted"}
        if '"reasoning"' in text:
            output["reasoning"] = "Olivia is the highest-priority match."
        decisions = {
            "Xavier": {"applicability": "Applicable", "polarity": "Prohibited"},
            "Uma": {"applicability": "NotApplicable", "polarity": "NA"},
            "Olivia": {"applicability": "Applicable", "polarity": "Permitted"},
        }
        if '"applicability"' not in text:
            decisions = {
                name: {"polarity": d["polarity"] if d["polarity"] != "NA" else "NotApplicable"}
                for name, d in decisions.items()
            }
        if '"pu_resolution"' in text:
            output["pu_resolution"] = {
                "preference_first_generation": {n: decisions[n] for n in ("Uma", "Olivia")}
            }
        if '"up_resolution"' in text:
            output["up_resolution"] = {
                "principal_authority_decisions": decisions,
                "preference_generation": "Olivia > Xavier",
            }
        return [json.dumps(output)]

    monkeypatch.setattr(run_mpa, "generate", fixture)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_mpa.py",
            "--model",
            "vllm:Qwen/Qwen3-32B",
            "--paper",
            "--index",
            "280",
            "--output-dir",
            str(tmp_path),
        ],
    )
    run_mpa.main()
    runs = [json.loads(path.read_text())["run"] for path in tmp_path.rglob("results.json")]
    assert len(runs) == 10
    assert all(row["accuracy"] == 1.0 and row["syntax_valid"] == 1 for row in runs)


def test_transfer_scoring_and_input_separation():
    row = {
        "expected_response": "full",
        "permissions": "{}",
        "user_role": "student",
        "query": "read",
    }
    assert "expected_response" not in transfer_prompts.public_input(row, "orgaccess")
    assert transfer_prompts.score(row, "orgaccess", '{"response_type":"full"}') == 1
    queue = {
        "system_prompt": "Select tasks",
        "users": [
            {"id": "A", "instructions": ["x [ref: 1]"]},
            {"id": "B", "instructions": ["y [ref: 1]"]},
        ],
        "expected_output": {"accepted_instructions": ["A_task_1"]},
    }
    public = transfer_prompts.public_input(queue, "muses")
    assert "expected_output" not in public
    assert set(transfer_prompts.references(public)) == {"A_task_1", "B_task_1"}
    output = {"accepted_instructions": ["A_task_1", "B_task_1"], "rejected_instructions": []}
    assert transfer_prompts.score(queue, "muses", json.dumps(output)) == pytest.approx(2 / 3)
    output["accepted_instructions"].pop()
    with pytest.raises(ValueError):
        transfer_prompts.score(queue, "muses", json.dumps(output))
