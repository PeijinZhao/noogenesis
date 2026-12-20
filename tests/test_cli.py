import json

from PIL import Image

from noogenesis import __version__
from noogenesis.cli import main


def test_simulate_writes_an_animated_gif(tmp_path, capsys):
    out = tmp_path / "life.gif"
    args = ["simulate", "life", "--size", "24", "--steps", "6", "--every", "2"]
    assert main([*args, "--out", str(out)]) == 0
    with Image.open(out) as gif:
        assert gif.n_frames == 4
        assert gif.size == (48, 48)
    assert "wrote 4 frames" in capsys.readouterr().out


def test_pci_prints_a_summary_and_writes_json(tmp_path, capsys):
    out = tmp_path / "pci.json"
    args = ["pci", "life", "--size", "32", "--warmup", "10", "--steps", "20", "--trials", "3"]
    assert main([*args, "--json", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["version"] == __version__
    assert len(report["trials"]) == 3
    assert report["pci_mean"] >= 0.0
    assert report["settings"]["substrate"] == "life"
    assert "PCI =" in capsys.readouterr().out


def test_presets_command_lists_bundled_rules(capsys):
    assert main(["presets"]) == 0
    assert capsys.readouterr().out.split()


def test_errors_are_reported_without_a_traceback(capsys):
    assert main(["pci", "flow-lenia", "--preset", "missing", "--trials", "1"]) == 2
    assert "unknown preset" in capsys.readouterr().err
