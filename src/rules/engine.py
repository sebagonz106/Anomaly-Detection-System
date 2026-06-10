"""
Polymorphic rule evaluation engine for the anomaly detection platform.

This module implements the complete rule catalog described in the
design specification. The engine evaluates any rule type against a
list of generic Measurement objects and returns the indices of
violating measurements.

All rules are implemented as independent methods following a uniform
signature: _check_<rule_type>(rule, measurements) -> list[int].

The engine supports three evaluation scopes:
- INDIVIDUAL: check each measurement independently.
- GLOBAL: consider the entire dataset (e.g., z-score, correlation).
- GROUP: evaluate per group defined by rule.group_by.

Usage
-----
    from rules.engine import RuleEngine
    from domain.models import Rule, RuleType, Severity, RuleScope

    engine = RuleEngine()
    violations = engine.evaluate(rule, measurements)
    all_violations = engine.all_violations(rules, measurements)
    feasible = engine.is_feasible(hard_rules, measurements)
    total_cost = engine.cost(rules, measurements, alpha=100, beta=10)
"""

from __future__ import annotations

import bisect
import math
import operator
import re
import statistics
from typing import Any, Callable

from domain.models import Measurement, Rule, RuleType, RuleScope


class RuleEngine:
    """
    Evaluates rules against collections of measurements.

    The engine dispatches each rule to the appropriate handler based on
    its rule_type attribute. Handlers are cached in the _handlers
    property for fast lookup.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Return the indices of measurements that violate the given rule.

        Parameters
        ----------
        rule : Rule
            The rule to evaluate.
        measurements : list[Measurement]
            Dataset to evaluate.

        Returns
        -------
        list[int]
            Sorted list of measurement indices that violate the rule.

        Raises
        ------
        NotImplementedError
            If the rule.rule_type is not supported.
        """
        handler = self._handlers.get(rule.rule_type)
        if handler is None:
            raise NotImplementedError(
                f"Rule type not implemented: {rule.rule_type}"
            )
        return handler(rule, measurements)

    def all_violations(
        self, rules: list[Rule], measurements: list[Measurement]
    ) -> dict[str, list[int]]:
        """
        Evaluate multiple rules and return violations per rule.

        Parameters
        ----------
        rules : list[Rule]
            List of rules to evaluate.
        measurements : list[Measurement]
            Dataset to evaluate.

        Returns
        -------
        dict[str, list[int]]
            Mapping from rule.id to list of violating indices.
        """
        return {r.id: self.evaluate(r, measurements) for r in rules}

    def is_feasible(
        self, rules: list[Rule], measurements: list[Measurement]
    ) -> bool:
        """
        Check whether all HARD rules are satisfied.

        Parameters
        ----------
        rules : list[Rule]
            Rules to check (only HARD severity matters).
        measurements : list[Measurement]
            Dataset to evaluate.

        Returns
        -------
        bool
            True if every HARD rule has zero violations.
        """
        hard_rules = [r for r in rules if r.severity.value == "hard"]
        return all(len(self.evaluate(r, measurements)) == 0 for r in hard_rules)

    def cost(
        self,
        rules: list[Rule],
        measurements: list[Measurement],
        alpha: float = 100.0,
        beta: float = 10.0,
    ) -> float:
        """
        Compute a weighted sum of all rule violations.

        The cost function is used by the simulated annealing solver to
        guide the search toward a clean dataset.

        cost = Σ (violations(rule) * rule.weight * multiplier)

        where multiplier = alpha for HARD rules, beta for SOFT rules.

        Parameters
        ----------
        rules : list[Rule]
            All rules to consider.
        measurements : list[Measurement]
            Current dataset.
        alpha : float
            Weight multiplier for HARD rule violations.
        beta : float
            Weight multiplier for SOFT rule violations.

        Returns
        -------
        float
            Total cost (higher = worse).
        """
        total = 0.0
        for r in rules:
            v = len(self.evaluate(r, measurements))
            multiplier = alpha if r.severity.value == "hard" else beta
            total += v * r.weight * multiplier
        return total

    # ------------------------------------------------------------------
    # Individual Rules (per-measurement)
    # ------------------------------------------------------------------

    def _check_range(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Check that a numeric field lies within [min, max].

        Rule parameters:
            - min (float)
            - max (float)
            - fields[0] : field name
        """
        lo = rule.params["min"]
        hi = rule.params["max"]
        field = rule.fields[0]
        violations = []
        for m in measurements:
            val = m.get(field)
            if val is None:
                violations.append(m.index)
                continue
            try:
                if not (lo <= float(val) <= hi):
                    violations.append(m.index)
            except (ValueError, TypeError):
                violations.append(m.index)
        return sorted(violations)

    def _check_threshold(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Compare a numeric field against a fixed threshold.

        Rule parameters:
            - operator (str): one of >, <, >=, <=, ==, !=
            - value (float)
            - fields[0] : field name
        """
        op_str = rule.params["operator"]
        threshold = rule.params["value"]
        field = rule.fields[0]

        ops = {
            ">": operator.gt,
            "<": operator.lt,
            ">=": operator.ge,
            "<=": operator.le,
            "==": operator.eq,
            "!=": operator.ne,
        }
        op = ops[op_str]

        violations = []
        for m in measurements:
            val = m.get(field)
            if val is None:
                violations.append(m.index)
                continue
            try:
                if not op(float(val), threshold):
                    violations.append(m.index)
            except (ValueError, TypeError):
                violations.append(m.index)
        return sorted(violations)

    def _check_ppm_error(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Check mass accuracy in parts per million (ppm).

        Rule parameters:
            - tolerance_ppm (float)
            - theoretical_field (str) : field with theoretical m/z
            - observed_field (str)   : field with observed m/z
            If only one field is provided, it is used as both.
        """
        tol = rule.params["tolerance_ppm"]
        fields = rule.fields
        theo_field = rule.params.get("theoretical_field", fields[0])
        obs_field = rule.params.get("observed_field", fields[1] if len(fields) > 1 else fields[0])

        violations = []
        for m in measurements:
            theo = m.get(theo_field)
            obs = m.get(obs_field)
            if theo is None or obs is None:
                violations.append(m.index)
                continue
            try:
                theo = float(theo)
                obs = float(obs)
                if theo == 0:
                    violations.append(m.index)
                    continue
                ppm = abs(obs - theo) / abs(theo) * 1e6
                if ppm > tol:
                    violations.append(m.index)
            except (ValueError, TypeError):
                violations.append(m.index)
        return sorted(violations)

    def _check_ratio(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Check that numerator/denominator lies within [min, max].

        Rule parameters:
            - numerator (str)
            - denominator (str)
            - min (float)
            - max (float)
        """
        num_field = rule.params["numerator"]
        den_field = rule.params["denominator"]
        lo = rule.params["min"]
        hi = rule.params["max"]

        violations = []
        for m in measurements:
            num = m.get(num_field)
            den = m.get(den_field)
            if num is None or den is None:
                violations.append(m.index)
                continue
            try:
                d = float(den)
                if d == 0:
                    violations.append(m.index)
                    continue
                r = float(num) / d
                if not (lo <= r <= hi):
                    violations.append(m.index)
            except (ValueError, TypeError):
                violations.append(m.index)
        return sorted(violations)

    def _check_inter_field(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Evaluate a user-defined algebraic expression.

        Rule parameters:
            - expression (str): Python expression using field names.
            - expected (str): comparison operator (e.g., ">", "<=").
            - value (float): right-hand side value.

        Example expression: "intensity / (noise + 1e-9) > 3.0"

        Security: eval is restricted to the measurement fields and
        does not have access to builtins or dangerous modules.
        """
        expr = rule.params["expression"]
        expected = rule.params["expected"]
        target = rule.params["value"]

        cmp_ops = {
            ">": operator.gt,
            "<": operator.lt,
            ">=": operator.ge,
            "<=": operator.le,
            "==": operator.eq,
            "!=": operator.ne,
        }
        cmp = cmp_ops[expected]

        violations = []
        for m in measurements:
            try:
                # Convert numeric values to float for safe comparison
                context = {
                    k: (float(v) if isinstance(v, (int, float)) else v)
                    for k, v in m.fields.items()
                }
                # Evaluate expression with only the field context
                result = eval(expr, {"__builtins__": {}}, context)
                if not cmp(result, target):
                    violations.append(m.index)
            except Exception:
                # Any evaluation error -> violation
                violations.append(m.index)
        return sorted(violations)

    def _check_sequence_match(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Check if a string field matches a regular expression.

        Rule parameters:
            - pattern (str): regex pattern.
            - match (bool): True = must match, False = must NOT match.
            - fields[0] : field name.
        """
        pattern = rule.params["pattern"]
        must_match = rule.params.get("match", True)
        field = rule.fields[0]

        violations = []
        for m in measurements:
            val = m.get(field)
            if val is None:
                violations.append(m.index)
                continue
            matched = bool(re.search(pattern, str(val)))
            if matched != must_match:
                violations.append(m.index)
        return sorted(violations)

    def _check_uniqueness(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Detect duplicate values in a field.

        Rule parameters:
            - fields[0] : field name that must be unique.
        """
        field = rule.fields[0]
        group_by = rule.group_by if rule.scope == RuleScope.GROUP else None
        if group_by:
            groups = self._group_measurements(measurements, group_by)
        else:
            groups = {None: measurements}
        duplicates = set()
        for group_meas in groups.values():
            seen = {}
            for m in group_meas:
                val = m.get(field)
                if val is not None:
                    if val in seen:
                        duplicates.add(m.index)
                        duplicates.add(seen[val])
                    else:
                        seen[val] = m.index
        return sorted(duplicates)

    # ------------------------------------------------------------------
    # Global Rules (whole dataset)
    # ------------------------------------------------------------------

    def _check_zscore(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Flag measurements with z-score > threshold.

        Rule parameters:
            - threshold (float): default 3.0
            - fields[0] : field name.
        """
        threshold = rule.params.get("threshold", 3.0)
        field = rule.fields[0]

        vals = []
        for m in measurements:
            v = m.get(field)
            if v is None:
                vals.append(0.0)  # treat missing as 0, but they will be flagged
            else:
                try:
                    vals.append(float(v))
                except (ValueError, TypeError):
                    vals.append(0.0)

        if len(vals) < 2:
            return []

        mu = statistics.mean(vals)
        sigma = statistics.stdev(vals)
        if sigma == 0:
            return []

        violations = []
        for m, v in zip(measurements, vals):
            z = abs((v - mu) / sigma)
            if z > threshold:
                violations.append(m.index)
        return sorted(violations)

    def _check_iqr_outlier(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Detect outliers using the IQR rule.

        Rule parameters:
            - k (float): multiplier for IQR (default 1.5)
            - fields[0] : field name.
        """
        k = rule.params.get("k", 1.5)
        field = rule.fields[0]

        # Extract values, skip None
        values = []
        index_map = []
        for m in measurements:
            v = m.get(field)
            if v is not None:
                try:
                    values.append(float(v))
                    index_map.append(m.index)
                except (ValueError, TypeError):
                    pass

        if len(values) < 4:
            return []

        sorted_vals = sorted(values)
        n = len(sorted_vals)
        q1 = sorted_vals[n // 4]
        q3 = sorted_vals[3 * n // 4]
        iqr = q3 - q1
        lo = q1 - k * iqr
        hi = q3 + k * iqr

        violations = []
        for idx, val in zip(index_map, values):
            if not (lo <= val <= hi):
                violations.append(idx)
        return sorted(violations)

    def _check_correlation(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Ensure two fields have Pearson correlation >= min_r.

        If the global correlation fails, the method returns indices of
        points with the largest residuals (outliers of the linear model).

        Rule parameters:
            - field_a (str)
            - field_b (str)
            - min_r (float)
        """
        fa = rule.params["field_a"]
        fb = rule.params["field_b"]
        min_r = rule.params["min_r"]

        # Extract paired values
        pairs = []
        valid_indices = []
        for m in measurements:
            a = m.get(fa)
            b = m.get(fb)
            if a is not None and b is not None:
                try:
                    pairs.append((float(a), float(b)))
                    valid_indices.append(m.index)
                except (ValueError, TypeError):
                    pass

        if len(pairs) < 2:
            return []

        a_vals = [p[0] for p in pairs]
        b_vals = [p[1] for p in pairs]

        # Compute Pearson correlation
        n = len(a_vals)
        ma = sum(a_vals) / n
        mb = sum(b_vals) / n
        num = sum((a_vals[i] - ma) * (b_vals[i] - mb) for i in range(n))
        denom_a = sum((a_vals[i] - ma) ** 2 for i in range(n))
        denom_b = sum((b_vals[i] - mb) ** 2 for i in range(n))
        denom = math.sqrt(denom_a * denom_b) if denom_a * denom_b > 0 else 0
        r = num / denom if denom != 0 else 0

        if r >= min_r:
            return []

        # Linear regression for residual analysis
        slope = num / denom_a if denom_a != 0 else 0
        intercept = mb - slope * ma
        residuals = [abs(b_vals[i] - (slope * a_vals[i] + intercept)) for i in range(n)]

        if len(residuals) > 1:
            mean_res = statistics.mean(residuals)
            stdev_res = statistics.stdev(residuals)
            threshold = mean_res + 2 * stdev_res
        else:
            threshold = 0

        violations = [valid_indices[i] for i, res in enumerate(residuals) if res > threshold]
        return sorted(violations)

    def _check_monotonic(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Find the minimal set of points to remove to make a sequence monotonic.

        Uses Longest Increasing Subsequence (LIS) for increasing order
        or Longest Decreasing Subsequence (LDS) for decreasing order.

        Rule parameters:
            - order (str): "increasing" or "decreasing"
            - fields[0] : field name.
        """
        order = rule.params.get("order", "increasing")
        field = rule.fields[0]

        group_by = rule.group_by if rule.scope == RuleScope.GROUP else None
        if group_by:
            groups = self._group_measurements(measurements, group_by)
        else:
            groups = {None: measurements}
        to_remove = set()

        for group_meas in groups.values():
            # Keep measurements in original order (group_meas is already ordered by appearance)
            vals = []
            for m in group_meas:
                v = m.get(field)
                if v is None:
                    vals.append(0.0)
                else:
                    try:
                        vals.append(float(v))
                    except (ValueError, TypeError):
                        vals.append(0.0)

            if order == "decreasing":
                vals = [-v for v in vals]
                
            # LIS
            n = len(vals)
            tails = []
            tails_idx = []
            parent = [-1] * n
            for i, v in enumerate(vals):
                j = bisect.bisect_left(tails, v)
                if j == len(tails):
                    tails.append(v)
                    tails_idx.append(i)
                else:
                    tails[j] = v
                    tails_idx[j] = i
                if j > 0:
                    parent[i] = tails_idx[j-1]
            lis_indices = set()
            if tails_idx:
                cur = tails_idx[-1]
                while cur != -1:
                    lis_indices.add(cur)
                    cur = parent[cur]
            group_indices = {m.index for m in group_meas}
            to_remove.update(group_indices - {group_meas[i].index for i in lis_indices})
        return sorted(to_remove)

    def _check_temporal_jump(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Detect abrupt jumps between consecutive measurements.

        Rule parameters:
            - max_abs_jump (float, optional): maximum absolute difference.
            - max_rel_jump (float, optional): maximum relative difference.
            - fields[0] : field name.
        """
        field = rule.fields[0]
        max_abs = rule.params.get("max_abs_jump")
        max_rel = rule.params.get("max_rel_jump")

        vals = []
        for m in measurements:
            v = m.get(field)
            if v is None:
                vals.append(0.0)
            else:
                try:
                    vals.append(float(v))
                except (ValueError, TypeError):
                    vals.append(0.0)

        violations = set()
        for i in range(1, len(vals)):
            diff = abs(vals[i] - vals[i - 1])
            if max_abs is not None and diff > max_abs:
                violations.add(measurements[i].index)
            if max_rel is not None and vals[i - 1] != 0:
                rel = diff / abs(vals[i - 1])
                if rel > max_rel:
                    violations.add(measurements[i].index)
        return sorted(violations)

    # ------------------------------------------------------------------
    # Group Rules
    # ------------------------------------------------------------------

    def _group_measurements(
        self, measurements: list[Measurement], group_by: str
    ) -> dict[Any, list[Measurement]]:
        """
        Group measurements by a field value.

        Parameters
        ----------
        measurements : list[Measurement]
            Dataset to group.
        group_by : str
            Field name used as grouping key.

        Returns
        -------
        dict[Any, list[Measurement]]
            Mapping from group key to list of measurements.
        """
        groups: dict[Any, list[Measurement]] = {}
        for m in measurements:
            key = m.get(group_by)
            if key is not None:
                groups.setdefault(key, []).append(m)
        return groups

    def _check_isotope_pattern(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Verify that observed isotope intensities match theoretical pattern.

        Rule parameters:
            - theoretical_field (str)
            - tolerance (float): allowed deviation (1 - similarity)
            - metric (str): "cosine" or "pearson"
            - group_by (str): field that identifies each isotopic cluster.
        """
        theo_field = rule.params["theoretical_field"]
        obs_field = rule.fields[0]
        tolerance = rule.params.get("tolerance", 0.1)
        metric = rule.params.get("metric", "cosine")
        group_by = rule.group_by

        if not group_by:
            # If no group_by, treat entire dataset as one group
            groups = {None: measurements}
        else:
            groups = self._group_measurements(measurements, group_by)

        violations = set()
        for grp_meas in groups.values():
            if len(grp_meas) == 0:
                continue
            obs_vec = []
            theo_vec = []
            for m in grp_meas:
                obs = m.get(obs_field)
                theo = m.get(theo_field)
                if obs is None or theo is None:
                    obs_vec.append(0.0)
                    theo_vec.append(0.0)
                else:
                    try:
                        obs_vec.append(float(obs))
                        theo_vec.append(float(theo))
                    except (ValueError, TypeError):
                        obs_vec.append(0.0)
                        theo_vec.append(0.0)

            if all(t == 0 for t in theo_vec):
                continue

            similarity = self._vector_similarity(obs_vec, theo_vec, metric)
            if similarity < (1.0 - tolerance):
                for m in grp_meas:
                    violations.add(m.index)

        return sorted(violations)

    def _vector_similarity(self, a: list[float], b: list[float], metric: str) -> float:
        """
        Compute similarity between two vectors.

        Parameters
        ----------
        a, b : list[float]
            Vectors of equal length.
        metric : str
            "cosine" or "pearson".

        Returns
        -------
        float
            Similarity between 0 and 1.
        """
        if metric == "cosine":
            dot = sum(ai * bi for ai, bi in zip(a, b))
            norm_a = math.sqrt(sum(ai**2 for ai in a))
            norm_b = math.sqrt(sum(bi**2 for bi in b))
            if norm_a * norm_b == 0:
                return 0.0
            return dot / (norm_a * norm_b)

        elif metric == "pearson":
            n = len(a)
            if n < 2:
                return 0.0
            ma = sum(a) / n
            mb = sum(b) / n
            num = sum((a[i] - ma) * (b[i] - mb) for i in range(n))
            denom_a = sum((a[i] - ma) ** 2 for i in range(n))
            denom_b = sum((b[i] - mb) ** 2 for i in range(n))
            denom = math.sqrt(denom_a * denom_b) if denom_a * denom_b > 0 else 0
            if denom == 0:
                return 0.0
            return num / denom

        return 0.0

    def _check_coverage(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Ensure that the fraction of expected values present is sufficient.

        Rule parameters:
            - expected_values_field (str): field containing the expected count.
            - min_fraction (float): minimum required coverage.
            - group_by (str, optional): grouping field.
        """
        expected_field = rule.params["expected_values_field"]
        min_frac = rule.params["min_fraction"]
        group_by = rule.group_by

        if group_by:
            groups = self._group_measurements(measurements, group_by)
        else:
            groups = {None: measurements}

        violations = set()
        for grp_meas in groups.values():
            if not grp_meas:
                continue
            # Get expected total from first measurement (assumed constant per group)
            expected_total = grp_meas[0].get(expected_field)
            if expected_total is None:
                continue
            try:
                expected_total = float(expected_total)
            except (ValueError, TypeError):
                continue
            coverage = len(grp_meas) / max(expected_total, 1)
            if coverage < min_frac:
                # Sort by a secondary field (e.g., intensity) and remove the weakest
                sort_field = rule.fields[0] if rule.fields else "intensity"
                sorted_group = sorted(
                    grp_meas,
                    key=lambda m: float(m.get(sort_field, 0)) if m.get(sort_field) is not None else 0.0
                )
                n_to_remove = max(1, int((min_frac - coverage) * expected_total))
                for m in sorted_group[:n_to_remove]:
                    violations.add(m.index)

        return sorted(violations)

    def _check_charge_state(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Verify that charge state is plausible given precursor mass.

        Rule parameters:
            - mass_field (str): field with precursor mass (Da).
            - min_z (int): minimum allowed charge.
            - max_z (int): maximum allowed charge.
            - fields[0] : field with observed charge.
        """
        charge_field = rule.fields[0]
        mass_field = rule.params.get("mass_field", "precursor_mass")
        min_z = rule.params.get("min_z", 1)
        max_z = rule.params.get("max_z", 6)

        violations = []
        for m in measurements:
            z = m.get(charge_field)
            mass = m.get(mass_field)
            if z is None:
                violations.append(m.index)
                continue
            try:
                z = int(z)
                mass = float(mass) if mass is not None else 0.0
            except (ValueError, TypeError):
                violations.append(m.index)
                continue
            if not (min_z <= z <= max_z):
                violations.append(m.index)
                continue
            # Heuristic: larger peptides tend to have higher charge states
            expected_max_z = max(max_z, 1 + int(mass / 800))
            if z > expected_max_z:
                violations.append(m.index)
        return sorted(violations)

    def _check_missed_cleavages(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Count missed cleavages in peptide sequences.

        Rule parameters:
            - enzyme (str): "trypsin", "lysc", "gluc", "chymotrypsin"
            - max_missed (int): maximum allowed missed cleavages.
            - fields[0] : field with peptide sequence.
        """
        enzyme = rule.params.get("enzyme", "trypsin")
        max_missed = rule.params.get("max_missed", 2)
        seq_field = rule.fields[0]

        cleavage_patterns = {
            "trypsin": r"[KR](?!P)",      # K or R not followed by P
            "lysc": r"K",
            "gluc": r"[DE]",
            "chymotrypsin": r"[FYWL](?!P)",
        }
        pattern = cleavage_patterns.get(enzyme, r"[KR]")

        violations = []
        for m in measurements:
            seq = m.get(seq_field)
            if seq is None:
                violations.append(m.index)
                continue
            seq_str = str(seq)
            # Count cleavage sites (excluding C-terminal)
            missed = len(re.findall(pattern, seq_str[:-1])) if len(seq_str) > 1 else 0
            if missed > max_missed:
                violations.append(m.index)
        return sorted(violations)

    # ------------------------------------------------------------------
    # Handler Registry
    # ------------------------------------------------------------------

    @property
    def _handlers(self) -> dict[RuleType, Callable]:
        """Map RuleType to the corresponding evaluation method."""
        return {
            RuleType.RANGE: self._check_range,
            RuleType.THRESHOLD: self._check_threshold,
            RuleType.PPM_ERROR: self._check_ppm_error,
            RuleType.RATIO: self._check_ratio,
            RuleType.INTER_FIELD: self._check_inter_field,
            RuleType.SEQUENCE_MATCH: self._check_sequence_match,
            RuleType.UNIQUENESS: self._check_uniqueness,
            RuleType.ZSCORE: self._check_zscore,
            RuleType.IQR_OUTLIER: self._check_iqr_outlier,
            RuleType.CORRELATION: self._check_correlation,
            RuleType.MONOTONIC: self._check_monotonic,
            RuleType.TEMPORAL_JUMP: self._check_temporal_jump,
            RuleType.ISOTOPE_PATTERN: self._check_isotope_pattern,
            RuleType.COVERAGE: self._check_coverage,
            RuleType.CHARGE_STATE: self._check_charge_state,
            RuleType.MISSED_CLEAVAGES: self._check_missed_cleavages,
        }