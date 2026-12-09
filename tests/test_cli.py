import os
from agentrouter import cli


def test_cli_imports_and_parses(capsys):
    import pytest
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "prepare" in capsys.readouterr().out


def test_dotenv(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text('# c\nFAKE_KEY_A="abc123"\nFAKE_KEY_B=\nFAKE_KEY_C=\'xyz\'\n', encoding="utf-8")
    for k in ("FAKE_KEY_A", "FAKE_KEY_B", "FAKE_KEY_C"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FAKE_KEY_C", "already-set")
    cli.load_dotenv(str(f))
    assert os.environ["FAKE_KEY_A"] == "abc123"          # quotes stripped
    assert "FAKE_KEY_B" not in os.environ                 # empty value ignored
    assert os.environ["FAKE_KEY_C"] == "already-set"      # real env wins
    for k in ("FAKE_KEY_A", "FAKE_KEY_B"):
        os.environ.pop(k, None)
