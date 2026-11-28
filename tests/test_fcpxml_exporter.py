import pytest
from studio.edit_engine.fcpxml_exporter import DaVinciExporter


def test_fcpxml_generation():
    exporter = DaVinciExporter(fps=24, width=1920, height=1080)
    keeps = [(0.2, 4.5), (5.1, 8.3)]
    xml = exporter.generate_fcpxml("raw_footage.mp4", keeps, project_name="Auto Cut Test")
    assert "<!DOCTYPE fcpxml>" in xml
    assert '<fcpxml version="1.9">' in xml
    assert 'name="Cut 001"' in xml
    assert 'name="Cut 002"' in xml
    assert '</spine>' in xml


def test_edl_generation():
    exporter = DaVinciExporter(fps=24)
    keeps = [(0.0, 4.0), (5.0, 9.0)]
    edl = exporter.generate_edl("raw_footage.mp4", keeps, title="TEST_EDL")
    assert "TITLE: TEST_EDL" in edl
    assert "FCM: NON-DROP FRAME" in edl
    assert "001  AX       V     C" in edl
