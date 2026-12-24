"""Tests of the --numbers-only mode of reproduce_all.py: harmless last-digit differences are listed
as DIFFERS, everything else is still a FAIL.  Uses copies of the stored data; no computation.

    python -m pytest code/test_numbers_only.py -q
"""
import re
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reproduce_all as R  # noqa: E402

FILES = ("dpma_boundary_generated.csv", "dpma_fold_scaling_generated.csv", "dpma_offgate_phase.csv",
         "dpma_offgate_dense.csv", "dpma_offgate_phase.json", "dpma_endpoint_law.txt")


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    """A copy of the stored data and figures in place of outputs/."""
    monkeypatch.setattr(R, "TAB", tmp_path)
    monkeypatch.setattr(R, "FIG", tmp_path)
    for name in FILES:
        shutil.copy(R.DATA / name, tmp_path)
    for fig in R.FIGURES:
        shutil.copy(R.REF_FIG / f"{fig}.pdf", tmp_path)
    return tmp_path


def status(name, numbers_only=True):
    checks = [c for c in R.check_list() if len(c) == 4 and name in c[0]]
    assert len(checks) == 1
    lines, *_ = R.evaluate(checks, numbers_only=numbers_only)
    return lines[0].split()[0]


def edit(path, old, new):
    raw = path.read_text()
    assert old in raw
    path.write_text(raw.replace(old, new, 1))


def test_only_the_twelve_byte_comparisons_have_a_fallback():
    checks = R.check_list()
    assert len(checks) == 96
    assert sum(len(c) == 4 for c in checks) == len(FILES) + len(R.FIGURES) == 12
    assert all(len(c) == 3 for c in R.full_checks())


@pytest.mark.parametrize("name", FILES)
def test_identical_and_missing_files(outputs, name):
    assert status(name) == status(name, numbers_only=False) == "PASS"
    (outputs / name).unlink()
    assert status(name) == status(name, numbers_only=False) == "FAIL"


@pytest.mark.parametrize("name, old, last_digit, wrong", [
    ("dpma_boundary_generated.csv", "3.9451307144", "3.9451307145", "3.9451308144"),
    ("dpma_fold_scaling_generated.csv", "0.00474200268776", "0.00474200268777", "0.00474200278776"),
    ("dpma_offgate_phase.csv", "3.06465692619", "3.06465692620", "3.06465702619"),
    ("dpma_offgate_dense.csv", "5.81630212661341", "5.81630212661349", "5.81630222661341"),
    ("dpma_offgate_phase.json", "5.816302186418567", "5.816302186418561", "5.816302286418567"),
    ("dpma_endpoint_law.txt", "2.92232", "2.92233", "2.92242"),
])
def test_last_digit_differs_and_wrong_number_fails(outputs, name, old, last_digit, wrong):
    edit(outputs / name, old, last_digit)
    assert status(name) == "DIFFERS"
    assert status(name, numbers_only=False) == "FAIL"
    edit(outputs / name, last_digit, wrong)
    assert status(name) == "FAIL"


@pytest.mark.parametrize("name", FILES)
def test_missing_last_entry_fails(outputs, name):
    path = outputs / name
    raw = path.read_text().rstrip("\n")
    if name.endswith(".json"):
        path.write_text(re.sub(r'\{[^{}]*\}(?=\s*\]\s*\}$)', "", raw).replace("},\n    \n", "}\n"))
        assert len(R.jload(path)["kmax_convergence"]) == len(R.jload(R.DATA / name)["kmax_convergence"]) - 1
    else:
        path.write_text(raw[:raw.rindex("\n") + 1])
    assert status(name) == "FAIL"


def test_words_nan_and_residuals(outputs):
    name = "dpma_offgate_dense.csv"
    path = outputs / name
    good = path.read_text()
    edit(path, "3.902e-13", "4.902e-13")          # round-off of the residual
    assert status(name) == "DIFFERS"
    for old, new in (("3.902e-13", "3.902e-9"), ("5.81630212661341", "nan"), ("lower,", "upper,")):
        path.write_text(good)
        edit(path, old, new)
        assert status(name) == "FAIL"


@pytest.mark.parametrize("name, old, new", [
    ("dpma_offgate_phase.json", '"n_max_moments": 2', '"n_max_moments": 1'),        # a count
    ("dpma_endpoint_law.txt", "smallest clean theta=0.2", "smallest clean theta=0.3"),
    ("dpma_fold_scaling_generated.csv", "3.04,", "3.05,"),
    ("dpma_offgate_phase.csv", ",160.0", ",160.1"),
])
def test_counts_and_parameters_have_to_be_equal(outputs, name, old, new):
    edit(outputs / name, old, new)
    assert status(name) == "FAIL"


@pytest.mark.parametrize("name, old, other_platform, wrong", [
    # differences seen between arm64 and x86_64 at small b, and larger ones
    ("dpma_offgate_dense.csv", "0.00141448272101715", "0.00141448271948813", "0.00141448276101715"),
    ("dpma_offgate_phase.json", '"b_direct": 1.4187415105710693e-06', '"b_direct": 1.4187413241196788e-06',
     '"b_direct": 1.4187515105710693e-06'),
    ("dpma_offgate_phase.json", '"delta_b": 0.0', '"delta_b": 1.4654943925052066e-14', '"delta_b": 2e-08'),
    ("dpma_offgate_phase.json", '"delta_tau": 1.8680038852553205e-11', '"delta_tau": 1.867986364548213e-11',
     '"delta_tau": 0.0'),
    ("dpma_offgate_phase.json", '"delta_b": 6.99554814076464e-09', '"delta_b": 6.995424239875092e-09',
     '"delta_b": -1e-10'),
    # tau at small b is known better than b
    ("dpma_offgate_dense.csv", "0.00375491574219151", "0.00375491586610", "0.00375491949710"),
    # residuals: solved rows below 5e-8, evaluated mirror rows below 1.5e-7
    ("dpma_offgate_dense.csv", "1.697e-08,xi", "4.9e-08,xi", "5.1e-08,xi"),
    ("dpma_offgate_dense.csv", "1.771e-08,mirror", "1.4e-07,mirror", "1.6e-07,mirror"),
])
def test_solver_tolerance(outputs, name, old, other_platform, wrong):
    edit(outputs / name, old, other_platform)
    assert status(name) == "DIFFERS"
    edit(outputs / name, other_platform, wrong)
    assert status(name) == "FAIL"


def test_figures(outputs):
    path = outputs / "fig2_threshold.pdf"
    raw = path.read_bytes()
    path.write_bytes(raw.replace(b"%%EOF", b"% x\n%%EOF"))
    assert status("fig2_threshold") == "DIFFERS"
    assert status("fig2_threshold", numbers_only=False) == "FAIL"
    for wrong in (raw[:len(raw) // 2], b"%PDF-1.4\n%%EOF\n", (outputs / "fig1_model_morphology.pdf").read_bytes()):
        path.write_bytes(wrong)
        assert status("fig2_threshold") == "FAIL"
