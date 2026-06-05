"""
Unit tests for the synthetic mass‑spectrometry data generator.

These tests verify correct generation of four experiment types (MS1, DDA,
proteomics, isotope), anomaly injection, ground‑truth tracking, serialisation,
and reproducibility.  The tests use pytest fixtures to keep the code DRY and
to ensure each test starts with a fresh simulator instance.

To run all tests::

    pytest test_generator.py -v

or from the project root (if the module is importable)::

    pytest tests/test_generator.py

Dependencies
------------
pytest >= 8.0
"""

import json
import tempfile
from typing import Any

import pytest

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / ".." / "src"))

from domain.generator import MassSpecSimulator
from domain.models import Measurement


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------

@pytest.fixture
def sim() -> MassSpecSimulator:
    """Return a MassSpecSimulator with a fixed seed for reproducible tests."""
    return MassSpecSimulator(seed=42)


@pytest.fixture
def batch(sim: MassSpecSimulator) -> list[dict[str, Any]]:
    """Generate the default batch (4 types × 4 rates) once for reuse."""
    return sim.generate_batch()


# -----------------------------------------------------------------------------
# Tests for constructor and reproducibility
# -----------------------------------------------------------------------------

def test_seed_reproducibility() -> None:
    """Two simulators with the same seed produce identical data."""
    sim1 = MassSpecSimulator(seed=123)
    sim2 = MassSpecSimulator(seed=123)

    ms1_1, gt1 = sim1.generate_ms1(n=10, anomaly_rate=0.2)
    ms1_2, gt2 = sim2.generate_ms1(n=10, anomaly_rate=0.2)

    # Compare measurement fields (index and all dynamic fields)
    for m1, m2 in zip(ms1_1, ms1_2):
        assert m1.index == m2.index
        assert m1.fields == m2.fields
        assert m1.raw_row == m2.raw_row
    assert gt1 == gt2


def test_different_seeds_produce_different_data() -> None:
    """Different seeds give (with high probability) different outputs."""
    simA = MassSpecSimulator(seed=1)
    simB = MassSpecSimulator(seed=2)

    ms1_a, _ = simA.generate_ms1(n=100, anomaly_rate=0.1)
    ms1_b, _ = simB.generate_ms1(n=100, anomaly_rate=0.1)

    # Check that at least one field differs somewhere
    all_equal = True
    for ma, mb in zip(ms1_a, ms1_b):
        if ma.fields != mb.fields:
            all_equal = False
            break
    assert not all_equal, "Seeds 1 and 2 produced identical data"


# -----------------------------------------------------------------------------
# Tests for generate_ms1
# -----------------------------------------------------------------------------

def test_ms1_basic_properties(sim: MassSpecSimulator) -> None:
    """Generated MS1 data has the correct length and required fields."""
    n = 150
    meas, gt = sim.generate_ms1(n=n, anomaly_rate=0.0)

    assert len(meas) == n
    assert len(gt) == 0  # no anomalies

    required_fields = {"mz", "intensity", "noise", "snr", "rt"}
    for m in meas:
        assert set(m.fields.keys()) == required_fields
        assert isinstance(m.index, int)
        assert 0 <= m.index < n


def test_ms1_anomaly_injection(sim: MassSpecSimulator) -> None:
    """Anomalies are injected at the requested rate and correctly tracked."""
    n = 500
    rate = 0.2
    meas, gt = sim.generate_ms1(n=n, anomaly_rate=rate)

    # Count how many measurements have a non‑'none' anomaly_type
    anomaly_cnt = sum(1 for m in meas if m.raw_row.get("anomaly_type") != "none")
    expected_cnt_low = int(n * rate * 0.7)   # allow some random variation
    expected_cnt_high = int(n * rate * 1.3)

    assert expected_cnt_low <= anomaly_cnt <= expected_cnt_high
    assert len(gt) == anomaly_cnt
    # All ground truth indices point to actual anomalous rows
    for idx in gt:
        assert meas[idx].raw_row["anomaly_type"] in {
            "out_of_range_mz", "negative_intensity", "spike", "low_snr"
        }


def test_ms1_edge_cases(sim: MassSpecSimulator) -> None:
    """Handle zero sample and 100% anomaly rate gracefully."""
    # n = 0
    meas, gt = sim.generate_ms1(n=0, anomaly_rate=0.1)
    assert meas == []
    assert gt == []

    # anomaly_rate = 1.0 (all anomalies)
    meas, gt = sim.generate_ms1(n=50, anomaly_rate=1.0)
    assert len(gt) == 50
    for m in meas:
        assert m.raw_row["anomaly_type"] != "none"


# -----------------------------------------------------------------------------
# Tests for generate_dda
# -----------------------------------------------------------------------------

def test_dda_basic_properties(sim: MassSpecSimulator) -> None:
    """DDA output has correct fields and no anomalies when rate=0."""
    n = 200
    meas, gt = sim.generate_dda(n=n, anomaly_rate=0.0)

    assert len(meas) == n
    assert len(gt) == 0

    expected_fields = {
        "peptide_sequence", "precursor_mz", "theoretical_mz", "ppm_error",
        "charge", "score", "retention_time", "missed_cleavages", "mass", "enzyme"
    }
    for m in meas:
        assert set(m.fields.keys()) == expected_fields
        # ppm_error should be small (within 5 sigma)
        assert m.fields["ppm_error"] < 5 * 5.0 + 1  # ppm_sigma=5, allow small margin


def test_dda_anomaly_types(sim: MassSpecSimulator) -> None:
    """All four DDA anomaly types appear and ground truth is correct."""
    n = 400
    rate = 0.5
    meas, gt = sim.generate_dda(n=n, anomaly_rate=rate)

    anomaly_types_seen = set()
    for idx in gt:
        atype = meas[idx].raw_row["anomaly_type"]
        anomaly_types_seen.add(atype)

    expected = {"high_ppm", "invalid_charge", "low_score", "high_missed_cleavages"}
    # With enough samples all should appear
    assert expected.issubset(anomaly_types_seen)


# -----------------------------------------------------------------------------
# Tests for generate_proteomics
# -----------------------------------------------------------------------------

def test_proteomics_output_structure(sim: MassSpecSimulator) -> None:
    """Proteomics output contains protein grouping and coverage."""
    n_proteins = 10
    pep_per_prot = 4
    meas, gt = sim.generate_proteomics(
        n_proteins=n_proteins,
        peptides_per_protein=pep_per_prot,
        anomaly_rate=0.0
    )

    # Number of rows varies because each protein can have 2..pep_per_prot detected peptides
    min_rows = n_proteins * 2
    max_rows = n_proteins * pep_per_prot
    assert min_rows <= len(meas) <= max_rows
    assert len(gt) == 0

    # Check coverage field is computed correctly
    for m in meas:
        coverage = m.fields["coverage"]
        expected_peptides = m.fields["expected_peptides"]
        n_detected = m.fields["peptide_index"] + 1  # index from 0, but we need per‑protein count
        # Not easy to check exact coverage; just ensure it's between 0 and 1
        assert 0.0 <= coverage <= 1.0
        # And that it matches at the row level? Coverage is same for all peptides of a protein.
        # We'll trust the generator logic.


def test_proteomics_anomalies(sim: MassSpecSimulator) -> None:
    """Extreme ratio and zero intensity anomalies are correctly injected."""
    meas, gt = sim.generate_proteomics(n_proteins=20, peptides_per_protein=5, anomaly_rate=0.3)

    # Verify that for each anomaly index, the corresponding row has a recognised type
    for idx in gt:
        atype = meas[idx].raw_row["anomaly_type"]
        assert atype in {"extreme_ratio", "zero_intensity", "duplicate_peptide"}

    # Spot check: if extreme_ratio, ratio should be >=50
    for idx in gt:
        atype = meas[idx].raw_row["anomaly_type"]
        if atype == "extreme_ratio":
            ratio = meas[idx].fields["ratio"]
            assert ratio >= 50.0
        if atype == "zero_intensity":
            assert meas[idx].fields["intensity_A"] == 0.0
            assert meas[idx].fields["ratio"] == 0.0


# -----------------------------------------------------------------------------
# Tests for generate_isotope_pattern
# -----------------------------------------------------------------------------

def test_isotope_pattern_length(sim: MassSpecSimulator) -> None:
    """Isotope output respects n_compounds and isotopes_per_compound."""
    n_comp = 10
    iso_per = 5
    meas, gt = sim.generate_isotope_pattern(
        n_compounds=n_comp,
        isotopes_per_compound=iso_per,
        anomaly_rate=0.0
    )
    assert len(meas) == n_comp * iso_per
    assert len(gt) == 0

    # Check monotonic decrease of theoretical intensities for each compound?
    for i in range(0, len(meas), iso_per):
        theo_vals = [meas[i + k].fields["theoretical_intensity"] for k in range(iso_per)]
        # Theoretical pattern should be non‑increasing
        assert all(theo_vals[k] >= theo_vals[k+1] for k in range(len(theo_vals)-1))


def test_isotope_anomalies(sim: MassSpecSimulator) -> None:
    """Pattern inversion and spike anomalies appear correctly."""
    meas, gt = sim.generate_isotope_pattern(n_compounds=20, isotopes_per_compound=4, anomaly_rate=0.4)
    for idx in gt:
        atype = meas[idx].raw_row["anomaly_type"]
        assert atype in {"pattern_inversion", "intensity_spike"}

        if atype == "intensity_spike":
            # Observed intensity should be at least 5× theoretical
            obs = meas[idx].fields["observed_intensity"]
            theo = meas[idx].fields["theoretical_intensity"]
            # Allow numerical error due to noise
            assert obs >= 4.5 * theo


# -----------------------------------------------------------------------------
# Tests for generate_batch and describe_instance
# -----------------------------------------------------------------------------

def test_batch_default_shape(batch: list[dict[str, Any]]) -> None:
    """Default batch has 4 experiment types × 4 anomaly rates = 16 instances."""
    assert len(batch) == 16

    # Each instance must have required keys
    for inst in batch:
        assert "experiment_type" in inst
        assert "anomaly_rate" in inst
        assert "measurements" in inst
        assert "ground_truth" in inst
        assert isinstance(inst["measurements"], list)
        assert isinstance(inst["ground_truth"], list)


def test_batch_custom_parameters(sim: MassSpecSimulator) -> None:
    """generate_batch respects custom type and rate lists."""
    types = ["ms1", "dda"]
    rates = [0.05, 0.30]
    batch = sim.generate_batch(experiment_types=types, anomaly_rates=rates)

    assert len(batch) == len(types) * len(rates)
    exp_types_in_batch = {inst["experiment_type"] for inst in batch}
    assert exp_types_in_batch == set(types)

    rates_in_batch = {inst["anomaly_rate"] for inst in batch}
    assert rates_in_batch == set(rates)


def test_describe_instance(sim: MassSpecSimulator, batch: list[dict[str, Any]]) -> None:
    """describe_instance returns a sensible summary dict."""
    inst = batch[0]
    desc = sim.describe_instance(inst)

    assert desc["experiment_type"] == inst["experiment_type"]
    assert desc["anomaly_rate"] == inst["anomaly_rate"]
    assert desc["n_total"] == len(inst["measurements"])
    assert desc["n_anomalies"] == len(inst["ground_truth"])
    assert isinstance(desc["fields"], list)
    # fields should match the first measurement's keys (if any)
    if inst["measurements"]:
        first_keys = list(inst["measurements"][0].fields.keys())
        assert desc["fields"] == first_keys


# -----------------------------------------------------------------------------
# Tests for save_instances (file I/O)
# -----------------------------------------------------------------------------

def test_save_instances(sim: MassSpecSimulator, batch: list[dict[str, Any]]) -> None:
    """save_instances writes valid JSON files to a temporary directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        paths = sim.save_instances(batch, path=tmpdir)

        assert len(paths) == len(batch)
        for p in paths:
            assert Path(p).exists()
            # Try to load and validate structure
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)

            assert "experiment_type" in data
            assert "anomaly_rate" in data
            assert "ground_truth" in data
            assert "measurements" in data
            assert isinstance(data["measurements"], list)


def test_save_instances_respects_counter(sim: MassSpecSimulator) -> None:
    """Multiple calls to save_instances produce distinct filenames."""
    single_instance = sim.generate_batch(experiment_types=["ms1"], anomaly_rates=[0.1])
    with tempfile.TemporaryDirectory() as tmpdir:
        paths1 = sim.save_instances(single_instance, path=tmpdir)
        paths2 = sim.save_instances(single_instance, path=tmpdir)

        # Two calls → two files with different names (counter part)
        assert len(paths1) == 1
        assert len(paths2) == 1
        assert paths1[0] != paths2[0]
        # Both should exist
        assert Path(paths1[0]).exists()
        assert Path(paths2[0]).exists()


# -----------------------------------------------------------------------------
# Tests for _build_isotope_pattern (private but tested via public method)
# -----------------------------------------------------------------------------

def test_isotope_pattern_extrapolation(sim: MassSpecSimulator) -> None:
    """_build_isotope_pattern correctly truncates and extrapolates."""
    # Request a shorter pattern than the built‑in one
    short = sim._build_isotope_pattern(3)
    assert len(short) == 3
    assert short == [1.0, 0.55, 0.18]

    # Request a longer pattern – extrapolation by halving
    long = sim._build_isotope_pattern(8)
    assert len(long) == 8
    # Last two should be approximately half of the previous
    assert long[6] == long[5] * 0.5
    assert long[7] == long[6] * 0.5


# -----------------------------------------------------------------------------
# Tests for error handling
# -----------------------------------------------------------------------------

def test_generate_batch_unknown_type(sim: MassSpecSimulator) -> None:
    """Asking for an invalid experiment type raises ValueError."""
    with pytest.raises(ValueError, match="Unknown experiment type"):
        sim.generate_batch(experiment_types=["not_a_real_type"])


def test_generate_ms1_invalid_range(sim: MassSpecSimulator) -> None:
    """Passing an mz_range with min>max still works (the generator uses uniform)."""
    # This is not an error per se, but ensure it doesn't crash.
    meas, _ = sim.generate_ms1(n=10, mz_range=(1000.0, 100.0))
    # The uniform distribution would swap, but we just want no exception.
    assert len(meas) == 10


# -----------------------------------------------------------------------------
# Additional edge: measurements have correct index ordering
# -----------------------------------------------------------------------------

def test_measurement_index_sequence(sim: MassSpecSimulator) -> None:
    """Indices must be consecutive starting from 0 for each generation call."""
    meas, _ = sim.generate_ms1(n=100)
    indices = [m.index for m in meas]
    assert indices == list(range(100))

    meas, _ = sim.generate_proteomics(n_proteins=5, peptides_per_protein=3)
    indices = [m.index for m in meas]
    assert indices == list(range(len(meas)))


# -----------------------------------------------------------------------------
# If run directly, allow pytest to discover tests
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])