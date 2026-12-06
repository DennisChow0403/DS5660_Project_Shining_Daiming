import json
import sys

from scripts import summarize_runs


def fake_run(root, name, mode, seed, cers):
    run = root / name / "run"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(dict(augmentation=mode, seed=seed, model="conv")))
    lines = [dict(epoch=e + 1, train_seconds=60.0, max_memory_gb=0.5, val_cer=c, val_exact=0.5) for e, c in enumerate(cers)]
    (run / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in lines) + "\n")
    (run / "val_report.json").write_text(json.dumps(dict(letters_only=dict(cer=0.08))))


def test_groups_by_mode_and_pairs_with_none(tmp_path, monkeypatch, capsys):
    fake_run(tmp_path, "aug-none-s0", "none", 0, [0.2, 0.10, 0.12])
    fake_run(tmp_path, "aug-none-s1", "none", 1, [0.2, 0.12])
    fake_run(tmp_path, "aug-combined-s0", "combined", 0, [0.2, 0.09, 0.08])
    fake_run(tmp_path, "aug-combined-s1", "combined", 1, [0.11, 0.2])
    out = tmp_path / "summary.json"
    monkeypatch.setattr(sys, "argv", ["summarize_runs", str(tmp_path / "aug-*"), "--out", str(out)])
    summarize_runs.main()
    table = capsys.readouterr().out
    assert "| none | 2 |" in table and "| combined | 2 |" in table
    groups = json.loads(out.read_text())["groups"]
    assert groups["none"]["val_cer"][0] == 0.11 and groups["combined"]["best_epoch"][0] == 2
    assert [round(d, 3) for d in groups["combined"]["diff_vs_none_per_seed"]] == [-0.02, -0.01]
