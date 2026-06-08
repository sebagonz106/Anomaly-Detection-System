#!/usr/bin/env python3
"""
Check how well the synthetic generator aligns with the built-in HARD rules.

For each experiment type (ms1, dda, proteomics, isotope), the script:
  1. Generates synthetic data with a given anomaly rate.
  2. Loads the corresponding experiment template.
  3. Evaluates all rules on the generated data.
  4. Prints:
       - Number of ground-truth anomalies.
       - Violation counts per rule.
       - Total unique measurements that violate any HARD rule (mandatory removals).
       - Whether the data would be feasible without removing the ground-truth anomalies.
"""

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / ".." / "src"))

from main import AnomalyDetectionBackend
from domain.models import Severity

def check_experiment(backend, exp_type: str, n: int = 150, anomaly_rate: float = 0.10, seed: int = 16):
    print(f"\n{'='*60}")
    print(f"Experiment: {exp_type.upper()}")
    print(f"{'='*60}")

    # Generate data
    meas, gt = backend.generate_experiment_data(exp_type, n=n, anomaly_rate=anomaly_rate, seed=seed)
    print(f"Ground-truth anomalies: {len(gt)}")

    # Load template and build spec
    template = backend.get_experiment_template(exp_type)
    spec = backend._build_spec_from_template(template, meas)

    # Get violations
    violations = backend.get_violations_summary(spec)

    # Separate HARD and SOFT rules
    hard_violations = {}
    soft_violations = {}
    for rule in spec.rules:
        rule_id = rule.id
        if rule.severity == Severity.HARD:
            hard_violations[rule_id] = violations.get(rule_id, [])
        else:
            soft_violations[rule_id] = violations.get(rule_id, [])

    # Print violation counts
    print("\nViolations (HARD rules):")
    for rule_id, indices in hard_violations.items():
        print(f"  {rule_id}: {len(indices)}")

    if soft_violations:
        print("\nViolations (SOFT rules):")
        for rule_id, indices in soft_violations.items():
            print(f"  {rule_id}: {len(indices)}")

    # Total unique measurements that violate any HARD rule (mandatory removals)
    hard_violating_indices = set().union(*hard_violations.values())
    print(f"\nTotal unique measurements violating any HARD rule: {len(hard_violating_indices)}")

    # Check if the ground-truth anomalies are a subset of HARD violations
    gt_set = set(gt)
    missing_gt = gt_set - hard_violating_indices
    if missing_gt:
        print(f"⚠️  {len(missing_gt)} ground-truth anomalies are NOT flagged by any HARD rule.")
        print(f"   (They may violate SOFT rules only, or be harmless by the rule set).")
    else:
        print("✓ All ground-truth anomalies are flagged by at least one HARD rule.")

    # Check if removing all ground-truth anomalies would satisfy HARD rules
    clean_if_gt_removed = [m for i, m in enumerate(meas) if i not in gt_set]
    feasible = backend.engine.is_feasible(spec.rules, clean_if_gt_removed)
    if feasible:
        print("✓ Removing only the ground-truth anomalies satisfies all HARD rules.")
    else:
        print("✗ Removing only the ground-truth anomalies does NOT satisfy all HARD rules.")
        print("   Additional normal points would need to be removed.")

if __name__ == "__main__":
    backend = AnomalyDetectionBackend()
    for exp_type in ["ms1", "dda", "proteomics", "isotope"]:
        # Use type-specific n values that match generator defaults
        n_defaults = {"ms1": 150, "dda": 200, "proteomics": 50, "isotope": 30}
        n = n_defaults.get(exp_type, 100)
        check_experiment(backend, exp_type, n=n, anomaly_rate=0.10)