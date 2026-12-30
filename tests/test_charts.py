import json
import xml.etree.ElementTree as ET

from tadeusz import charts
from tadeusz.data import ROOT


def test_charts_are_valid_and_show_the_saved_numbers(tmp_path, monkeypatch):
    monkeypatch.setattr(charts, "FOLDER", tmp_path)
    charts.main()
    result = json.loads((ROOT / "results" / "4_bielik_1.5b.json").read_text(encoding="utf-8"))
    drop = result["test_loss"]["untuned"] - result["test_loss"]["lora"]

    drawn = {path.stem: "".join(ET.parse(path).getroot().itertext()) for path in tmp_path.glob("*.svg")}
    assert set(drawn) == {"bielik_lora", "bielik_bits"}
    assert f"{drop:.3f}" in drawn["bielik_lora"]
    assert f"{result['precision']['4']['bytes'] / 1e9:.2f}" in drawn["bielik_bits"]
