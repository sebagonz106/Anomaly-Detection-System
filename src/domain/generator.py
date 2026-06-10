"""
Multi-experiment synthetic data generator for mass spectrometry and proteomics.

Supports four experiment archetypes, each with realistic field distributions
and domain-specific anomaly injection:

    MS1          — Low-resolution survey scan (m/z peaks)
    DDA          — Data-Dependent Acquisition (peptide identification)
    Proteomics   — Quantitative label-free protein profiling
    Isotope      — Isotopic distribution pattern validation

Each generator returns:
    (measurements: list[Measurement], ground_truth: list[int])

where ``ground_truth`` contains the indices of intentionally injected anomalies,
allowing downstream benchmark code to compute precision / recall / F1.

Usage
-----
    from simulation.generator import MassSpecSimulator

    sim = MassSpecSimulator(seed=42)

    # Single experiment
    measurements, gt = sim.generate_ms1(n=200, anomaly_rate=0.10)

    # Full benchmark batch (4 types * 4 anomaly rates = 16 instances)
    instances = sim.generate_batch()
    sim.save_instances(instances, path="domain/instances/")
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Any, Optional
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent / ".." / "src" / "domain"))

from .models import Measurement

# Type alias for a single benchmark instance dictionary
Instance = dict[str, Any]

class MassSpecSimulator:
    """
    Synthetic data generator for mass-spectrometry anomaly-detection benchmarks.

    All random operations are performed through a single ``numpy`` Generator
    (``self.rng``) seeded at construction time, guaranteeing full
    reproducibility across Python versions.

    Parameters
    ----------
    seed : int
        Master seed for all random number generation.  Change to produce
        different but equally reproducible datasets.
    """
    # Reference peptide database used by generate_dda().
    # Tuple layout: (sequence, monoisotopic_mass_Da, typical_charge, enzyme)
    PEPTIDE_DB: list[tuple[str, float, int, str]] = [
        ("PEPTIDE",             799.36,  2, "trypsin"),
        ("SAMPLEK",             686.37,  1, "trypsin"),
        ("ACDEFGHIK",          1017.48,  2, "trypsin"),
        ("LNQFAVR",             947.51,  2, "trypsin"),
        ("MGQIFVK",             804.46,  1, "trypsin"),
        ("TITLEVEPSDTIENVK",  1762.90,  3, "trypsin"),
        ("ALELAGNSK",           896.48,  2, "trypsin"),
        ("IINEPTAAAIAYGR",    1463.79,  3, "trypsin"),
        ("ELISNASDALDK",      1327.66,  2, "trypsin"),
        ("VVSTAEASSSK",       1030.51,  2, "trypsin"),
    ]

    # Theoretical normalised isotope abundances (M, M+1, M+2, M+3, M+4).
    # Derived from a typical ~600 Da peptide; good approximation for small organic molecules in metabolomics as well.
    ISOTOPE_PATTERN: list[float] = [1.000, 0.550, 0.180, 0.040, 0.006]


    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        # numpy legacy API seeded for functions that still require it
        np.random.seed(seed)
        # Modern Generator — preferred for all new code
        self.rng = np.random.default_rng(seed)
        # Persistent across save_instances calls to avoid file name collisions
        self._file_counter = 0
        

    def generate_ms1(
        self,
        n: int = 150,
        mz_range: tuple[float, float] = (100.0, 1000.0),
        anomaly_rate: float = 0.10,
        inject_global: bool = False,
        global_anomaly_rate: Optional[float] = None,
    ) -> tuple[list[Measurement], list[int]]:
        """
        Generate a synthetic MS1 spectrum.

        Each data point represents an observed m/z peak with associated
        intensity, noise estimate, signal-to-noise ratio (SNR), and
        chromatographic retention time (RT). After generating all measurements 
        and individual anomalies, optionally inject global anomalies

        Anomaly types injected
        ----------------------
        out_of_range_mz     : m/z value outside the instrument scan window
                              (either negative or above 1 100 Da)
        negative_intensity  : physically impossible negative signal
        spike               : intensity 100-500x above the local mean
                              (electronic artefact / contamination)
        low_snr             : intensity below half the noise floor; peak
                              indistinguishable from background

        Parameters
        ----------
        n : int
            Number of peaks to generate.
        mz_range : tuple[float, float]
            Valid (min, max) m/z window for the instrument.
        anomaly_rate : float
            Fraction of peaks that will be injected with an anomaly.
        inject_global : bool, default=False
            Inject global anomalies flag
        global_anomaly_rate : Optional[float], default=None
            Rate of global anomalies injected if required

        Returns
        -------
        measurements : list[Measurement]
            Generated data points.
        anomaly_indices : list[int]
            Indices (= ``Measurement.index``) of anomalous points.
        """
        measurements: list[Measurement] = []
        anomaly_indices: list[int] = []
        # Normalise mz_range
        low, high = mz_range
        if low > high:
            low, high = high, low

        for i in range(n):
            # --- Normal field values ---
            mz        = float(self.rng.uniform(low, high))
            intensity = float(self.rng.exponential(scale=10_000.0))
            noise     = float(self.rng.uniform(100.0, 500.0))
            # RT increases monotonically with small Gaussian jitter
            rt        = float(i * 0.1 + self.rng.normal(loc=0.0, scale=0.05))
            snr       = intensity / max(noise, 1.0)
            atype: str | None = None

            # --- Anomaly injection ---
            if self.rng.random() < anomaly_rate:
                atype = str(
                    self.rng.choice(
                        ["out_of_range_mz", "negative_intensity", "spike", "low_snr"]
                    )
                )
                if atype == "out_of_range_mz":
                    # Place m/z clearly outside the scan window
                    mz = float(self.rng.choice([low / 1.5, high * 1.5]))
                elif atype == "negative_intensity":
                    intensity = -abs(intensity)
                elif atype == "spike":
                    intensity *= float(self.rng.uniform(100.0, 500.0))
                elif atype == "low_snr":
                    # Intensity well below the noise floor
                    intensity = float(self.rng.uniform(0.0, noise * 0.5))

                snr = intensity / max(noise, 1.0)  # recalculate after mutation
                anomaly_indices.append(i)

            measurements.append(
                Measurement(
                    index=i,
                    fields={
                        "mz":        round(mz, 4),
                        "intensity": round(intensity, 2),
                        "noise":     round(noise, 2),
                        "snr":       round(snr, 3),
                        "rt":        round(rt, 3),
                    },
                    raw_row={"anomaly_type": atype or "none"},
                )
            )

        if inject_global:
            global_rate = global_anomaly_rate if global_anomaly_rate is not None else anomaly_rate
            self._inject_global_anomalies(
                measurements,
                anomaly_indices,
                global_rate,
                global_anomaly_types=["rt_non_monotonic", "duplicate_mz"],
            )

        return measurements, anomaly_indices


    def generate_dda(
        self,
        n: int = 200,
        ppm_sigma: float = 5.0,
        score_range: tuple[float, float] = (30.0, 200.0),
        rt_range: tuple[float, float] = (5.0, 90.0),
        anomaly_rate: float = 0.10,
        inject_global: bool = False,
        global_anomaly_rate: Optional[float] = None,
    ) -> tuple[list[Measurement], list[int]]:
        """
        Generate synthetic DDA peptide identifications (MS/MS search results).

        Each row represents one peptide-spectrum match (PSM) with precursor
        m/z, charge state, database-search score, retention time and missed-
        cleavage count. After generating all measurements and individual
        anomalies, optionally inject global anomalies.

        Anomaly types injected
        ----------------------
        high_ppm              : precursor mass error >> instrument tolerance
                                (typical threshold 10 ppm)
        invalid_charge        : charge state outside biologically feasible range
                                (0, 7, or 8 for tryptic peptides)
        low_score             : identification score below acceptance threshold;
                                likely a random spectral match
        high_missed_cleavages : more internal cleavage sites than allowed by
                                the database-search settings

        Parameters
        ----------
        n : int
            Number of PSMs to generate.
        ppm_sigma : float
            1-sigma Gaussian noise added to the theoretical m/z (in ppm-equivalent
            m/z units); controls how tight the normal mass-error distribution is.
        score_range : tuple[float, float]
            (min, max) score for non-anomalous identifications.
        rt_range : tuple[float, float]
            (min, max) retention time in minutes.
        anomaly_rate : float
            Fraction of PSMs that are anomalous.
        inject_global : bool, default=False
            Inject global anomalies flag
        global_anomaly_rate : Optional[float], default=None
            Rate of global anomalies injected if required

        Returns
        -------
        measurements : list[Measurement]
            Generated PSMs.
        anomaly_indices : list[int]
            Indices of anomalous PSMs.
        """
        measurements: list[Measurement] = []
        anomaly_indices: list[int] = []
        proton_mass = 1.007_276  # Da

        for i in range(n):
            # Cycle through the reference peptide database
            peptide, mass, z, enzyme = self.PEPTIDE_DB[i % len(self.PEPTIDE_DB)]

            # Theoretical m/z for the standard charge state
            theo_mz = (mass + z * proton_mass) / z
            # Observed m/z: theoretical + Gaussian instrument noise
            obs_mz_delta = self.rng.normal(loc=0.0, scale=ppm_sigma * theo_mz / 1e6)
            obs_mz = theo_mz + obs_mz_delta
            ppm_error = abs(obs_mz - theo_mz) / theo_mz * 1e6

            score = float(self.rng.uniform(*score_range))
            rt    = float(self.rng.uniform(*rt_range))
            # Missed cleavages: mostly 0, occasionally 1 or 2
            missed = int(self.rng.choice([0, 1, 2], p=[0.70, 0.20, 0.10]))
            atype: str | None = None

            if self.rng.random() < anomaly_rate:
                atype = str(
                    self.rng.choice(
                        ["high_ppm", "invalid_charge", "low_score", "high_missed_cleavages"]
                    )
                )
                if atype == "high_ppm":
                    # Shift m/z by 50-200 ppm (far beyond the 10 ppm threshold)
                    large_shift = float(
                        self.rng.uniform(50.0, 200.0) * theo_mz / 1e6
                        * float(self.rng.choice([-1.0, 1.0]))
                    )
                    obs_mz    = theo_mz + large_shift
                    ppm_error = abs(obs_mz - theo_mz) / theo_mz * 1e6

                elif atype == "invalid_charge":
                    # Charges 0, 7, 8 are unrealistic for tryptic peptides
                    z = int(self.rng.choice([0, 7, 8]))

                elif atype == "low_score":
                    # Random/noise matches score very low
                    score = float(self.rng.uniform(1.0, 15.0))

                elif atype == "high_missed_cleavages":
                    missed = int(self.rng.choice([3, 4, 5]))

                anomaly_indices.append(i)

            measurements.append(
                Measurement(
                    index=i,
                    fields={
                        "peptide_sequence":   peptide,
                        "precursor_mz":       round(float(obs_mz), 5),
                        "theoretical_mz":     round(float(theo_mz), 5),
                        "ppm_error":          round(float(ppm_error), 3),
                        "charge":             int(z),
                        "score":              round(float(score), 2),
                        "retention_time":     round(float(rt), 2),
                        "missed_cleavages":   int(missed),
                        "mass":               round(float(mass), 4),
                        "enzyme":             enzyme,
                    },
                    raw_row={"anomaly_type": atype or "none"},
                )
            )

        if inject_global:
            global_rate = global_anomaly_rate if global_anomaly_rate is not None else anomaly_rate
            self._inject_global_anomalies(
                measurements,
                anomaly_indices,
                global_rate,
                global_anomaly_types=["charge_mass_mismatch", "duplicate_peptide"],
            )

        return measurements, anomaly_indices


    def generate_proteomics(
        self,
        n_proteins: int = 50,
        peptides_per_protein: int = 5,
        intensity_scale: float = 1e7,
        log2_sigma: float = 0.3,  # biological variation
        anomaly_rate: float = 0.10,
        inject_global: bool = False,
        global_anomaly_rate: Optional[float] = None,
    ) -> tuple[list[Measurement], list[int]]:
        """
        Generate label-free quantitative proteomics data.

        Each row is a peptide-level quantification row belonging to a protein group. 
        Two conditions (A and B) are recorded, along with their ratio and log2-ratio; 
        protein sequence coverage is also estimated. After generating all measurements 
        and individual anomalies, optionally inject global anomalies.

        Anomaly types injected
        ----------------------
        extreme_ratio       : condition A/B ratio far beyond the dynamic range
                              of a typical biological experiment (50-500x)
        zero_intensity      : channel A has zero signal; likely a missing value
                              or failed detection that should not be quantified
        duplicate_peptide   : the same peptide index within the same protein
                              appears more than once — a database artefact

        Parameters
        ----------
        n_proteins : int
            Number of protein groups to generate.
        peptides_per_protein : int
            Maximum (expected) peptides per protein for coverage calculation.
        intensity_scale : float
            Mean intensity for the exponential distribution (arbitrary units).
        log2_sigma : float, default=0.3
            Sigma used in generating log2_ratio as N(0, log2_sigma)
        anomaly_rate : float
            Per-peptide probability of injecting an anomaly.
        inject_global : bool, default=False
            Inject global anomalies flag
        global_anomaly_rate : Optional[float], default=None
            Rate of global anomalies injected if required

        Returns
        -------
        measurements : list[Measurement]
            All peptide quantification rows.
        anomaly_indices : list[int]
            Indices of anomalous rows.
        """
        measurements: list[Measurement] = []
        anomaly_indices: list[int] = []
        global_index = 0  # monotone index across all proteins

        for p in range(n_proteins):
            prot_id = f"PROT_{p:04d}"
            # Randomly decide how many peptides were detected for this protein
            n_pep_detected = int(
                self.rng.integers(low=2, high=peptides_per_protein + 1)
            )
            coverage = round(n_pep_detected / peptides_per_protein, 2)

            for j in range(n_pep_detected):
                intensity_a = float(self.rng.exponential(scale=intensity_scale))
                atype: str | None = None

                if self.rng.random() >= anomaly_rate:
                    # Normal: realistic fold change
                    log2_ratio = float(self.rng.normal(0.0, log2_sigma))
                    ratio = 2.0 ** log2_ratio
                    intensity_b = intensity_a / ratio
                else:
                    # Anomaly injection
                    atype = str(
                        self.rng.choice(
                            ["extreme_ratio", "zero_intensity", "duplicate_peptide"]
                        )
                    )
                    if atype == "extreme_ratio":
                        ratio = float(self.rng.uniform(50.0, 500.0))
                        intensity_b = intensity_a / ratio
                    elif atype == "zero_intensity":
                        intensity_a = 0.0
                        ratio = 0.0
                        intensity_b = float(self.rng.exponential(scale=intensity_scale))
                    elif atype == "duplicate_peptide":
                        # Keep normal values; uniqueness rule will detect duplicate later.
                        log2_ratio = float(self.rng.normal(0.0, log2_sigma))
                        ratio = 2.0 ** log2_ratio
                        intensity_b = intensity_a / ratio
                    anomaly_indices.append(global_index)

                log2_ratio = np.log2(max(ratio, 1e-9))

                measurements.append(
                    Measurement(
                        index=global_index,
                        fields={
                            "protein_id":        prot_id,
                            "peptide_index":     int(j),
                            "intensity_A":       round(intensity_a, 2),
                            "intensity_B":       round(intensity_b, 2),
                            "ratio":             round(ratio, 4),
                            "log2_ratio":        round(float(log2_ratio), 4),
                            "coverage":          coverage,
                            "expected_peptides": int(peptides_per_protein),
                        },
                        raw_row={
                            "anomaly_type": atype or "none",
                            "protein":      prot_id,
                        },
                    )
                )
                global_index += 1

        if inject_global:
            global_rate = global_anomaly_rate if global_anomaly_rate is not None else anomaly_rate
            self._inject_global_anomalies(
                measurements,
                anomaly_indices,
                global_rate,
                global_anomaly_types=["low_coverage", "duplicate_peptide"],
            )

        return measurements, anomaly_indices


    def generate_isotope_pattern(
        self,
        n_compounds: int = 30,
        isotopes_per_compound: int = 5,
        obs_noise_pct: float = 0.10,
        anomaly_rate: float = 0.10,
        inject_global: bool = False,
        global_anomaly_rate: Optional[float] = None,
    ) -> tuple[list[Measurement], list[int]]:
        """
        Generate isotopic distribution data for compound identification.

        Each compound has ``isotopes_per_compound`` rows — one per isotope
        peak (M, M+1, M+2, …).  Observed intensities include small
        multiplicative noise around the theoretical pattern.

        Anomaly types injected
        ----------------------
        pattern_inversion   : the isotope abundance order is reversed (e.g.
                              M+4 has the highest intensity instead of M),
                              indicating misassignment or contamination
        intensity_spike     : one isotope peak is 5-20x brighter than expected;
                              indicates co-eluting isobaric species

        Parameters
        ----------
        n_compounds : int
            Number of distinct chemical compounds.
        isotopes_per_compound : int
            Number of isotope peaks per compound (typically 4-6).
        obs_noise_pct : float
            Relative noise level: observed = theoretical * Uniform(1-epsilon, 1+epsilon)
            where epsilon = obs_noise_pct.
        anomaly_rate : float
            Per-isotope-peak probability of anomaly injection.
        inject_global : bool, default=False
            Compatibility flag
        global_anomaly_rate : Optional[float], default=None
            Compatibility rate

        Returns
        -------
        measurements : list[Measurement]
            All isotope-peak rows.
        anomaly_indices : list[int]
            Indices of anomalous rows.
        """
        measurements: list[Measurement] = []
        anomaly_indices: list[int] = []
        global_index = 0

        # Extend or truncate the reference pattern to the requested length
        pattern = self._build_isotope_pattern(isotopes_per_compound)

        for c in range(n_compounds):
            compound_id = f"CPD_{c:03d}"
            # Base monoisotopic m/z drawn uniformly from the LC-MS window
            base_mz = float(self.rng.uniform(200.0, 800.0))

            for iso in range(isotopes_per_compound):
                theo_rel = pattern[iso]
                lo = 1.0 - obs_noise_pct
                hi = 1.0 + obs_noise_pct
                obs_rel = theo_rel * float(self.rng.uniform(lo, hi))
                atype: str | None = None

                if self.rng.random() < anomaly_rate:
                    atype = str(
                        self.rng.choice(["pattern_inversion", "intensity_spike"])
                    )
                    if atype == "pattern_inversion":
                        # Swap this peak's abundance with the mirror position
                        mirror_idx = (isotopes_per_compound - 1) - iso
                        obs_rel = pattern[mirror_idx] * float(
                            self.rng.uniform(lo, hi)
                        )
                    elif atype == "intensity_spike":
                        obs_rel *= float(self.rng.uniform(5.0, 20.0))

                    anomaly_indices.append(global_index)

                # Each isotope peak is separated by ~1.003 355 Da (the mass difference between C13 and C12)
                isotope_mz = base_mz + iso * 1.003_355

                measurements.append(
                    Measurement(
                        index=global_index,
                        fields={
                            "compound_id":            compound_id,
                            "isotope_index":          int(iso),
                            "mz":                     round(isotope_mz, 5),
                            "observed_intensity":     round(float(obs_rel), 6),
                            "theoretical_intensity":  round(float(theo_rel), 6),
                        },
                        raw_row={"anomaly_type": atype or "none"},
                    )
                )
                global_index += 1

        if inject_global:
            # no additional anomalies implemented - kept for future extension
            pass
        
        return measurements, anomaly_indices


    def generate_batch(
        self,
        experiment_types: list[str] | None = None,
        anomaly_rates: list[float] | None = None,
        inject_global: bool = True,
        global_anomaly_rate: Optional[float] = None,
    ) -> list[Instance]:
        """
        Generate a full cross-product of experiment types x anomaly rates.

        The default configuration produces 4 x 4 = 16 benchmark instances,
        covering the most common anomaly rates seen in real MS workflows.

        Parameters
        ----------
        experiment_types : list[str] | None
            Subset of ``{"ms1", "dda", "proteomics", "isotope"}``.
            Defaults to all four types.
        anomaly_rates : list[float] | None
            Anomaly injection rates to sweep over.
            Defaults to ``[0.05, 0.10, 0.20, 0.30]``.

        Returns
        -------
        list[Instance]
            Each element is a dict with keys:
            ``experiment_type``, ``anomaly_rate``,
            ``measurements`` (list[Measurement]), ``ground_truth`` (list[int]).
        """
        types: list[str] = experiment_types or ["ms1", "dda", "proteomics", "isotope"]
        rates: list[float] = anomaly_rates or [0.05, 0.10, 0.20, 0.30]

        generators = {
            "ms1":        self.generate_ms1,
            "dda":        self.generate_dda,
            "proteomics": self.generate_proteomics,
            "isotope":    self.generate_isotope_pattern,
        }

        unknown = set(types) - generators.keys()
        if unknown:
            raise ValueError(
                f"Unknown experiment type(s): {unknown}. "
                f"Valid types: {list(generators.keys())}"
            )

        instances: list[Instance] = []
        for exp_type in types:
            gen = generators[exp_type]
            for rate in rates:
                meas, gt = gen(
                            anomaly_rate=rate, 
                            inject_global=inject_global, 
                            global_anomaly_rate=global_anomaly_rate if global_anomaly_rate else rate
                            )
                instances.append(
                    {
                        "experiment_type": exp_type,
                        "anomaly_rate":    rate,
                        "measurements":    meas,
                        "ground_truth":    gt,
                    }
                )

        return instances

    def save_instances(
        self,
        instances: list[Instance],
        path: str = "domain/instances/",
    ) -> list[str]:
        """
        Serialise benchmark instances to JSON files on disk.

        File names encode the experiment type, anomaly rate, and a
        sequential counter so that multiple calls do not overwrite each other:

            ``{path}/{exp_type}_ar{rate_pct:02d}_{counter}.json``

        Parameters
        ----------
        instances : list[Instance]
            Output of :meth:`generate_batch`.
        path : str
            Target directory (created if absent).

        Returns
        -------
        list[str]
            Absolute paths of the written files.
        """
        os.makedirs(path, exist_ok=True)
        written: list[str] = []

        for inst in instances:
            rate_pct = int(round(inst["anomaly_rate"] * 100))
            fname = os.path.join(
                path,
                f"{inst['experiment_type']}_ar{rate_pct:02d}_{self._file_counter}.json",
            )
            self._file_counter += 1

            serialisable = {
                "experiment_type": inst["experiment_type"],
                "anomaly_rate":    inst["anomaly_rate"],
                "ground_truth":    inst["ground_truth"],
                "measurements": [
                    {
                        "index":   m.index,
                        "fields":  m.fields,
                        "raw_row": m.raw_row,
                    }
                    for m in inst["measurements"]
                ],
            }

            with open(fname, "w", encoding="utf-8") as f:
                json.dump(serialisable, f, indent=2, ensure_ascii=False)

            written.append(os.path.abspath(fname))

        return written

    # ==================================================================
    # Convenience / statistics helpers
    # ==================================================================

    def describe_instance(self, inst: Instance) -> dict[str, Any]:
        """
        Return a summary dict with key statistics for a single instance.

        Useful for quick sanity-checks without loading a benchmark runner.

        Parameters
        ----------
        inst : Instance
            A dict produced by :meth:`generate_batch`.

        Returns
        -------
        dict[str, Any]
            Keys: ``experiment_type``, ``anomaly_rate``, ``n_total``,
            ``n_anomalies``, ``fields``.
        """
        meas = inst["measurements"]
        return {
            "experiment_type": inst["experiment_type"],
            "anomaly_rate":    inst["anomaly_rate"],
            "n_total":         len(meas),
            "n_anomalies":     len(inst["ground_truth"]),
            "fields":          list(meas[0].fields.keys()) if meas else [],
        }

    # ==================================================================
    # Private helpers
    # ==================================================================

    def _build_isotope_pattern(self, length: int) -> list[float]:
        """
        Return a normalised isotope abundance pattern of the requested length.

        If ``length`` is shorter than the reference, the pattern is truncated.
        If longer, tailing peaks are extrapolated by halving successively
        (a rough but physically motivated approximation).

        Parameters
        ----------
        length : int
            Desired number of isotope peaks.

        Returns
        -------
        list[float]
            Normalised abundances, len == length, monotonically decreasing.
        """
        pattern = list(self.ISOTOPE_PATTERN)

        if length <= len(pattern):
            return pattern[:length]

        # Extrapolate: each extra peak ≈ half the previous
        while len(pattern) < length:
            pattern.append(pattern[-1] * 0.5)

        return pattern

    def _inject_global_anomalies(
        self,
        measurements: list[Measurement],
        anomaly_indices: list[int],
        anomaly_rate: float,
        global_anomaly_types: list[str],
    ) -> None:
        """
        Inject anomalies that affect global or group constraints.

        This modifies measurements in-place and updates anomaly_indices
        for each injected anomaly. It respects the given anomaly_rate
        (fraction of measurements to turn into global anomalies).

        Parameters
        ----------
        measurements : list[Measurement]
            The full list of measurements (will be modified).
        anomaly_indices : list[int]
            The ground truth list to which new anomaly indices are appended.
        anomaly_rate : float
            Fraction of measurements to turn into global anomalies.
        global_anomaly_types : list[str]
            Names of the global anomaly types to choose from.
        """
        n = len(measurements)
        if n == 0 or anomaly_rate <= 0:
            return

        # Avoid choosing the same measurement multiple times
        n_anomalies = max(1, int(round(anomaly_rate * n)))
        # Choose distinct indices
        choices = self.rng.choice(range(n), size=n_anomalies, replace=False)

        # Track already processed protein groups for low_coverage to avoid redundant work
        processed_groups = set()

        for idx in choices:
            atype = self.rng.choice(global_anomaly_types)
            m = measurements[idx]

            # Apply the anomaly
            if atype == "rt_non_monotonic":
                # Ensure retention time decreases compared to previous measurement
                if idx > 0:
                    prev_rt = measurements[idx - 1].fields.get("rt", 0.0)
                    curr_rt = m.fields.get("rt", 0.0)
                    # New rt = previous rt - a random positive number (0.5 to 5 min)
                    new_rt = prev_rt - self.rng.uniform(0.5, 5.0)
                    m.fields["rt"] = round(max(0.0, new_rt), 3)
                else:
                    # First measurement: make it larger than the second (still non-monotonic)
                    if n > 1:
                        next_rt = measurements[1].fields.get("rt", 10.0)
                        m.fields["rt"] = round(next_rt + self.rng.uniform(1.0, 10.0), 3)

            elif atype == "duplicate_mz":
                # Force m/z to equal a previous measurement's m/z (violates uniqueness)
                if idx > 0:
                    prev_mz = measurements[idx - 1].fields.get("mz")
                    if prev_mz is not None:
                        m.fields["mz"] = round(prev_mz, 4)

            elif atype == "charge_mass_mismatch":
                # Set charge to an implausibly high value for the given mass
                mass = m.fields.get("mass", 500.0)
                # Expected max charge ≈ 1 + mass/800, so we set charge = 2 + int(mass/400)
                new_charge = min(8, 2 + int(mass / 400))
                m.fields["charge"] = new_charge

            elif atype == "duplicate_peptide":
                # For proteomics or DDA: duplicate the peptide sequence of another measurement
                # in the same protein group (proteomics) or globally (DDA)
                group_key = m.fields.get("protein_id") or m.fields.get("peptide_sequence")
                if group_key is not None:
                    # Find another measurement with same group key (or same sequence)
                    candidates = [i for i, m2 in enumerate(measurements)
                                if i != idx and (m2.fields.get("protein_id") == group_key or
                                                m2.fields.get("peptide_sequence") == group_key)]
                    if candidates:
                        other = measurements[self.rng.choice(candidates)]
                        m.fields["peptide_sequence"] = other.fields.get("peptide_sequence", "DUPLICATE")

            elif atype == "low_coverage":
                # Only applicable to proteomics data (has "protein_id" and "expected_peptides")
                prot_id = m.fields.get("protein_id")
                if prot_id is not None and prot_id not in processed_groups:
                    processed_groups.add(prot_id)
                    # Find all measurements in this protein group
                    group_indices = [i for i, m2 in enumerate(measurements)
                                    if m2.fields.get("protein_id") == prot_id]
                    if len(group_indices) > 1:
                        # Remove a random subset (between 30% and 70% of them)
                        n_remove = max(1, int(len(group_indices) * self.rng.uniform(0.3, 0.7)))
                        to_remove = self.rng.choice(group_indices, size=n_remove, replace=False)
                        for rem_idx in to_remove:
                            # Mark each removed measurement as anomaly (if not already marked)
                            if measurements[rem_idx].raw_row.get("anomaly_type") == "none":
                                measurements[rem_idx].raw_row["anomaly_type"] = "low_coverage"
                                anomaly_indices.append(measurements[rem_idx].index)
                        # Also mark the current measurement if not already in to_remove
                        if idx not in to_remove:
                            anomaly_indices.append(m.index)

            # Record the anomaly on the chosen measurement (if not already handled by low_coverage)
            if atype != "low_coverage" or m.raw_row.get("anomaly_type") == "none":
                m.raw_row["anomaly_type"] = atype
                if m.index not in anomaly_indices:
                    anomaly_indices.append(m.index)

# ---------------------------------------------------------------------------
# Module-level convenience entry-point for quick CLI testing
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate synthetic mass-spectrometry benchmark instances."
    )
    parser.add_argument(
        "--output", default="simulation/instances/",
        help="Directory to write JSON files (default: simulation/instances/)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--types", nargs="+",
        choices=["ms1", "dda", "proteomics", "isotope"],
        default=None,
        help="Experiment types to include (default: all four)"
    )
    parser.add_argument(
        "--rates", nargs="+", type=float,
        default=None,
        help="Anomaly rates to sweep (default: 0.05 0.10 0.20 0.30)"
    )
    args = parser.parse_args()

    sim = MassSpecSimulator(seed=args.seed)
    batch = sim.generate_batch(
        experiment_types=args.types,
        anomaly_rates=args.rates,
    )
    paths = sim.save_instances(batch, path=args.output)

    print(f"Generated {len(paths)} instance(s) -> {args.output}")
    for inst in batch:
        info = sim.describe_instance(inst)
        print(
            f"  [{info['experiment_type']:>12s}]  "
            f"rate={info['anomaly_rate']:.0%}  "
            f"n={info['n_total']:>4d}  "
            f"anomalies={info['n_anomalies']:>3d}  "
            f"fields={info['fields']}"
        )
