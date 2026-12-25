"""The pages say what the result files say, and nothing else."""

import re

import pytest

from scorecard import report

R = {
    "test": {"models": {"card": {"auc": [0.7123, 0.70, 0.72]}}},
    "money": 12_345_678,
}


def test_a_number_is_filled_from_the_results():
    text = "AUC {{test|models|card|auc|0:.3f}}, {{money:million}} million, {{money:,}}"
    assert report.render(text, R) == "AUC 0.712, 12 million, 12,345,678"


def test_a_changed_page_is_noticed(tmp_path, monkeypatch, capsys):
    template, page = tmp_path / "t.md", tmp_path / "p.md"
    template.write_text("AUC {{test|models|card|auc|0:.3f}}")
    monkeypatch.setattr(report, "PAGES", {template: page})
    monkeypatch.setattr(report, "results", lambda: R)
    assert not report.build(check=True)  # not written yet
    assert report.build() and report.build(check=True)
    page.write_text(page.read_text().replace("0.712", "0.812"))
    assert not report.build(check=True)
    assert "does not match" in capsys.readouterr().out


@pytest.mark.parametrize("template", report.PAGES)
def test_every_table_in_the_templates_exists(template):
    for name in re.findall(r"\{\{table:(\w+)\}\}", template.read_text()):
        assert name in report.TABLES
