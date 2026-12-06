import csv
import json
import sys

from fingercoach import error_analysis
from fingercoach.error_analysis import DELETED, align, analyze


def test_align_marks_substitutions_deletions_and_insertions():
    assert align("hello", "hello") == list(zip("hello", "hello"))
    assert align("hello", "helo") in ([("h", "h"), ("e", "e"), ("l", None), ("l", "l"), ("o", "o")],
                                      [("h", "h"), ("e", "e"), ("l", "l"), ("l", None), ("o", "o")])
    assert align("cat", "cut") == [("c", "c"), ("a", "u"), ("t", "t")]
    assert align("ab", "abx") == [("a", "a"), ("b", "b"), (None, "x")]


def test_analyze_counts_letters_lookalikes_and_double_letters():
    report = analyze(["marry", "ram", "anna"], ["mauy", "uam", "ana"], signers=["s1", "s1", "s2"])
    assert report["confusion"][f"r>{DELETED}"] == 1 and report["confusion"]["r>u"] == 2
    assert report["per_letter"]["r"]["recall"] == 0 and report["per_letter"]["u"]["precision"] == 0
    assert report["per_letter"]["m"]["f1"] == 1
    assert report["lookalike_share_of_letter_substitutions"] == 1  # r->u is a look-alike pair
    assert report["double_letters"]["double"]["letters"] == 4  # rr, nn
    assert report["double_letters"]["double"]["deletion_rate"] == 0.5
    assert report["double_letters"]["single"]["deletion_rate"] == 0
    assert report["by_signer"]["s2"]["cer"] == 0.25


def test_cli_writes_report_and_plot(tmp_path, monkeypatch):
    csv_path = tmp_path / "p.predictions.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "signer", "collection", "label", "A"])
        for i, (label, hyp) in enumerate([("maria", "maria"), ("roger", "uogeu"), ("+1-555", "+1-55"), ("jim", "jin")]):
            w.writerow([i, f"s{i % 2}", "names", label, hyp])
    out, png = tmp_path / "e.json", tmp_path / "c.png"
    monkeypatch.setattr(sys, "argv", ["x", "--predictions", str(csv_path), "--model", "A", "--letters-only",
                                      "--out", str(out), "--plot", str(png)])
    error_analysis.main()
    report = json.loads(out.read_text())
    assert report["clips"] == 3 and report["top_substitutions"][0]["reference"] == "r"
    assert png.stat().st_size > 10_000
