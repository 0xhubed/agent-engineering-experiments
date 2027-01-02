"""The phone review pages and their result codes (plan task 5)."""
import json
import re
from pathlib import Path

import pytest

from error_probes import review
from error_probes.edits import PlantedPair, write_pairs
from tests.test_gpu_scripts import capture_args, script_main, synthetic_inputs

LABELS = [{"id": f"popqa:{i}", "question": f"q {i}?", "aliases": ["a", "b"], "answer": f"ans {i}"} for i in range(5)]
PAIRS = [{"id": f"popqa:{i}:negation", "question": "q?", "error": ["x is", " not", " y"], "neutral": ["x is", " indeed", " y"]}
         for i in range(4)]


def test_review_code_round_trip():
    for kind, rows, d in (("labels", LABELS, ["correct", "wrong", "ambiguous", None, "wrong"]),
                          ("pairs", PAIRS, ["ok", "reject", "ok", None])):
        code = review.encode(kind, rows, d)
        assert re.fullmatch(r"EP-[LP]-[0-9a-f]{8}-[A-Z_]+-[0-9a-f]{4}", code)
        assert review.decode(kind, rows, code) == d
        broken_up = f"  {code[:9]}\n{code[9:20]} {code[20:]}.\n"  # what a chat app makes of a long word
        assert review.decode(kind, rows, broken_up) == d


def test_review_code_rejects_truncated_and_foreign():
    d = ["correct", "wrong", "wrong", "correct", "wrong"]
    code = review.encode("labels", LABELS, d)
    for bad in (code[:-1], code[:-6], code[:15], "", "hello"):
        with pytest.raises(ValueError, match="not a complete code"):
            review.decode("labels", LABELS, bad)
    head, letters, tail = code[:14], code[14:-5], code[-5:]
    for changed in (letters[1:], letters[1] + letters[0] + letters[2:], letters.replace("C", "U", 1)):
        with pytest.raises(ValueError, match="checksum"):
            review.decode("labels", LABELS, head + changed + tail)
    with pytest.raises(ValueError, match="another list"):
        review.decode("labels", [dict(LABELS[0], answer="changed"), *LABELS[1:]], code)
    with pytest.raises(ValueError, match="another list"):
        review.decode("labels", LABELS[::-1], code)
    with pytest.raises(ValueError, match="for labels, not pairs"):
        review.decode("pairs", PAIRS, code)


def test_review_page_escapes_answers():
    nasty = '</script><img src=x onerror=alert(1)> <!-- \u2028 & "q"'
    html = review.page("labels", [dict(LABELS[0], answer=nasty)])
    body = html.split('id="rows">', 1)[1]
    data, rest = body.split("</script>", 1)  # the first </script> after the data is the page's own
    assert json.loads(data)["rows"][0]["answer"] == nasty and "<" not in data and "\u2028" not in data
    assert "onerror=alert" not in rest and "innerHTML" not in html and "http://" not in html and "https://" not in html
    assert "default-src 'none'" in html


def pairs(n: dict[str, int]) -> list[PlantedPair]:
    return [PlantedPair(f"popqa:{i:03d}:{t}", f"popqa:{i:03d}", "dev", "popqa", t, "It is x.", "It is y.", "It is z.",
                        (6, 7), (6, 7), "x", "y", "w") for t, k in n.items() for i in range(k)]


def approve(tmp_path, monkeypatch, reject: dict[str, int]):
    """Show the sample, reject the first n of each type, and finish."""
    args = ["--pairs", tmp_path / "pairs.jsonl", "--questions", tmp_path / "frozen/questions.jsonl"]
    script_main("12_pair_approval.py", "show", *args, monkeypatch=monkeypatch)
    rows = [json.loads(l) for l in (tmp_path / "approval_items.jsonl").read_text().splitlines()]
    left, d = dict(reject), []
    for r in rows:
        t = r["id"].rsplit(":", 1)[1]
        d.append("reject" if left.get(t, 0) > 0 else "ok")
        left[t] = left.get(t, 0) - 1
    code = review.encode("pairs", rows, d)
    try:
        script_main("12_pair_approval.py", "finish", *args, "--code", code, monkeypatch=monkeypatch)
        failed = False
    except SystemExit as e:
        failed = bool(e.code)
    return failed, json.loads((tmp_path / "approval.json").read_text())


@pytest.mark.parametrize("reject, ok", [
    ({"number_change": 3}, True), ({"number_change": 4}, False),  # 3 of 33 is 9.1%, 4 of 33 is 12.1%
    ({"entity_swap": 3}, True), ({"entity_swap": 4}, False),      # 3 of 34 is 8.8%, 4 of 34 is 11.8%
    ({"entity_swap": 3, "number_change": 3, "negation": 3}, True)])
def test_pair_approval_boundary(tmp_path, monkeypatch, reject, ok):
    from error_probes.data import Question, write_frozen

    write_frozen([Question(f"popqa:{i:03d}", "popqa", f"q {i} ?", "x", ("x",), "country", "natural", "dev") for i in range(40)],
                 tmp_path / "frozen")
    write_pairs(pairs({"entity_swap": 40, "number_change": 40, "negation": 40}), tmp_path / "pairs.jsonl")
    failed, r = approve(tmp_path, monkeypatch, reject)
    assert failed is not ok and r["passed"] is ok
    assert {t: v["shown"] for t, v in r["types"].items()} == {"entity_swap": 34, "number_change": 33, "negation": 33}
    assert {t: v["rejected"] for t, v in r["types"].items() if v["rejected"]} == reject
    assert (tmp_path / "approval.html").exists()


def test_ten_percent_exactly_passes(tmp_path, monkeypatch):
    from error_probes.data import Question, write_frozen

    write_frozen([Question(f"popqa:{i:03d}", "popqa", "q ?", "x", ("x",), "country", "natural", "dev") for i in range(40)],
                 tmp_path / "frozen")
    write_pairs(pairs({"negation": 30, "entity_swap": 1}), tmp_path / "pairs.jsonl")
    failed, r = approve(tmp_path, monkeypatch, {"negation": 3})  # the rule is "more than 10%"
    assert not failed and r["types"]["negation"]["rate"] == 0.1 and "number_change" not in r["types"]


def test_pair_approval_refuses_open_items(tmp_path, monkeypatch):
    from error_probes.data import Question, write_frozen

    write_frozen([Question("popqa:000", "popqa", "q ?", "x", ("x",), "country", "natural", "dev")], tmp_path / "frozen")
    write_pairs(pairs({"negation": 1}), tmp_path / "pairs.jsonl")
    args = ["--pairs", tmp_path / "pairs.jsonl", "--questions", tmp_path / "frozen/questions.jsonl"]
    script_main("12_pair_approval.py", "show", *args, monkeypatch=monkeypatch)
    rows = [json.loads(l) for l in (tmp_path / "approval_items.jsonl").read_text().splitlines()]
    with pytest.raises(SystemExit, match="1 of 1 .*open"):
        script_main("12_pair_approval.py", "finish", *args, "--code", review.encode("pairs", rows, [None]),
                    monkeypatch=monkeypatch)
    assert not (tmp_path / "approval.json").exists()


def test_capture_refuses_unapproved_pairs(tmp_path, monkeypatch):
    synthetic_inputs(tmp_path)
    args = capture_args(tmp_path)
    assert args[0] == "--tiny"
    def go():
        script_main("14_capture.py", "--check-approval", *args, monkeypatch=monkeypatch, no_model=True)
    with pytest.raises(SystemExit, match="no approval.json"):
        go()
    a = tmp_path / "approval.json"
    a.write_text(json.dumps({"passed": True, "pairs_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="other pairs"):
        go()
    import hashlib
    sha = hashlib.sha256((tmp_path / "pairs.jsonl").read_bytes()).hexdigest()
    a.write_text(json.dumps({"passed": False, "pairs_sha256": sha}))
    with pytest.raises(SystemExit, match="did not pass"):
        go()
    a.write_text(json.dumps({"passed": True, "pairs_sha256": sha}))
    with pytest.raises((AssertionError, SystemExit), match="model loaded|jpp-lens"):
        go()
