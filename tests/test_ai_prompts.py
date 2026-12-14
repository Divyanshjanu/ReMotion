"""experiments/ai_prompts.py: our prompts only, date order, secrets removed, long output cut."""
import json

from experiments import ai_prompts as ap

CLAUDE = [{"name": "ReMotion final project", "chat_messages": [
    {"sender": "human", "text": "make the squat game", "created_at": "2026-12-09T10:00:00Z", "attachments": [],
     "files": [{"file_name": "screen.png"}]},
    {"sender": "assistant", "text": "sure", "created_at": "2026-12-09T10:00:05Z"},
    {"sender": "human", "text": "key is b368b97b3a964c9eec892b96abe7cae8 ok", "created_at": "2026-12-08T09:00:00Z",
     "attachments": [], "files": []}]},
    {"name": "Anthropology notes", "chat_messages": [
        {"sender": "human", "text": "primates", "created_at": "2026-12-09T11:00:00Z"}]}]

CHATGPT = [{"title": "PR 22 review remotion", "mapping": {
    "a": {"message": {"author": {"role": "user"}, "content": {"parts": ["review this diff"]}, "create_time": 1797202800}},
    "b": {"message": {"author": {"role": "assistant"}, "content": {"parts": ["ok"]}, "create_time": 1797202801}},
    "c": {"message": None}}}]


def test_only_our_messages_in_date_order_from_both_tools():
    found = list(ap.claude_prompts(CLAUDE, "Divyansh")) + list(ap.chatgpt_prompts(CHATGPT, "Mustafa"))
    kept = sorted((p for p in found if ap.keep(p, ["remotion"], None)), key=lambda p: p["when"])
    assert [p["text"] for p in kept][:2] == ["key is b368b97b3a964c9eec892b96abe7cae8 ok", "make the squat game"]
    assert {p["tool"] for p in kept} == {"Claude", "ChatGPT"} and len(kept) == 3
    assert "primates" not in [p["text"] for p in kept] and "sure" not in [p["text"] for p in kept]


def test_secrets_are_removed_and_long_output_is_cut():
    assert "b368" not in ap.redact("key b368b97b3a964c9eec892b96abe7cae8")
    assert ap.redact("AccountKey=abc123==;EndpointSuffix=x") == "AccountKey=<removed>;EndpointSuffix=x"
    assert ap.redact("REMOTION_API_KEY=hello") == "REMOTION_API_KEY=<removed>"
    out = ap.shorten("x" * 50, 10)
    assert out.startswith("x" * 10) and "40 more characters" in out


def test_markdown_lists_every_prompt(tmp_path):
    prompts = list(ap.claude_prompts(CLAUDE, "Divyansh"))
    md = ap.to_markdown(sorted(prompts, key=lambda p: p["when"]), 1500)
    assert md.count("### ") == 3 and "Attached: screen.png" in md and "<removed key>" in md


def test_command_line(tmp_path, monkeypatch):
    c, g, out = tmp_path / "c.json", tmp_path / "g.json", tmp_path / "p.md"
    c.write_text(json.dumps(CLAUDE))
    g.write_text(json.dumps(CHATGPT))
    monkeypatch.setattr("sys.argv", ["x", "--claude", str(c), "--chatgpt", str(g), "--who-chatgpt", "Mustafa",
                                     "--match", "remotion", "--since", "2026-12-09", "--out", str(out)])
    ap.main()
    text = out.read_text()
    assert text.count("### ") == 2 and "Mustafa" in text and "b368" not in text
