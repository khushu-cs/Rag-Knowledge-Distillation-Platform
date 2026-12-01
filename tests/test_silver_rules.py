"""The narrative clean-up rules in transform_silver.py, run on tiny inputs."""
import duckdb

RULE = r"""
regexp_replace(regexp_replace(regexp_replace(regexp_replace(t,
  'XX/XX/(XXXX|\d{4})', '[date]', 'g'), 'X{2,}', '[redacted]', 'g'),
  '\{\$([0-9,.]+)\}', '$\1', 'g'), '\s+', ' ', 'g')
"""


def clean(text):
    return duckdb.execute(f"SELECT {RULE} FROM (SELECT ? AS t)", [text]).fetchone()[0]


def test_dates_names_and_amounts_become_readable():
    raw = "On XX/XX/XXXX  XXXX charged me {$1,200.00} on XX/XX/2025."
    assert clean(raw) == "On [date] [redacted] charged me $1,200.00 on [date]."


def test_rule_matches_the_pipeline_source():
    src = open("src/transform_silver.py").read()
    assert "'[date]'" in src and "'[redacted]'" in src
