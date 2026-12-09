"""Filter-pack clogging arbitration and outlier pump shard quarantine.

Reference scope
---------------
A pump position is never compared against the raw mixture of every slot reported in a batch.
Instead the gate maintains a *healthy reference population* per manifold beam:

1. The reference population is restricted to one box/beam (``beam_id``) so that a clogged
   pump in another box can never shift the baseline of healthy pumps.
2. Suspected clogged (``REPLACE_PACK``) and outlier (``QUARANTINED``) slots are removed from
   the population iteratively until the population is stable.  This prevents the pump that is
   actually clogged from biasing the very reference used to detect it.
3. The population is summarised with the median and the median-absolute-deviation (scaled by
   ``1.4826``) and floored with ``min_scale_guard`` so sparse readings cannot make the
   tolerance collapse.
4. ``REPLACE_PACK`` additionally requires at least ``_MIN_REPLACE_EVIDENCE`` valid readings;
   a single sparse reading is only escalated to ``WARN_WATCH`` instead of flip-flopping
   between replacement and normal.

Because the reference population contains exactly the slots that remain in the learning
subset, a healthy slot's deviation and therefore its verdict is identical to the verdict it
would receive if the clogged slots had never been reported at all.
"""

from __future__ import annotations

import hashlib
from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from spin_pump_reduce.denier_grad_sched.contracts import DecayWeightVector
from spin_pump_reduce.pack_clog_gate.contracts import (
    ClogGateVersionError,
    ManifoldDecision,
    PumpClogVerdict,
)
from spin_pump_reduce.pump_decimal_agg.contracts import (
    BatchReductionResult,
    PumpAggregateEntry,
    PumpChannelKey,
)
from spin_pump_reduce.spin_version_store.contracts import SpinRuleVersion, StaleBatchFrozenError
from spin_pump_reduce.spin_version_store.service import SpinVersionStore

_ZERO = Decimal("0.0000")
_ONE = Decimal("1.0000")
_QUARANTINE_WEIGHT = Decimal("0.1000")
_QUANT_4 = Decimal("0.0001")
_PREC = 50
_MAD_SCALE = Decimal("1.4826")
_MIN_REPLACE_EVIDENCE = 2
# With fewer than ``_MIN_REPLACE_EVIDENCE`` valid readings a slot only escalates straight to
# replacement when the score clears the threshold by this margin; scores near the boundary go to
# ``WARN_WATCH`` instead, which removes the replace/normal flip-flop caused by sparse readings.
_SPARSE_REPLACE_MARGIN = Decimal("1.25")
_MAX_REFINE_ITERATIONS = 4
_SCOPE_SAME_BEAM = "same_beam_healthy_median"
_SCOPE_GLOBAL = "global_healthy_mean"

_ISOLATING_ACTIONS = frozenset({"REPLACE_PACK", "QUARANTINED"})


def _median(ordered: list[Decimal]) -> Decimal:
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / Decimal("2")


class _ReferenceStats:
    """Robust same-beam reference population summarised once per beam."""

    __slots__ = ("ref", "spread", "count")

    def __init__(self, ref: Decimal, spread: Decimal, count: int) -> None:
        self.ref = ref
        self.spread = spread
        self.count = count


class PackClogGate:
    """Arbitrates pack replacement vs sensor-shard quarantine using canonical reduction moments."""

    def __init__(self, version_store: SpinVersionStore | None = None) -> None:
        self._store = version_store

    def _resolve_rule(
        self, batch_id: str, rule_version: int, rule: SpinRuleVersion | None
    ) -> SpinRuleVersion:
        if self._store is not None:
            try:
                active = self._store.assert_batch_allowed(batch_id, rule_version)
            except StaleBatchFrozenError as exc:
                raise ClogGateVersionError(str(exc)) from exc
            return rule if rule is not None and rule.version == active.version else active
        if rule is None:
            raise ClogGateVersionError("explicit SpinRuleVersion required when no store is attached")
        if rule.version != rule_version:
            raise ClogGateVersionError(f"rule version mismatch: {rule.version} vs {rule_version}")
        return rule

    @staticmethod
    def _valid_entries(reduction: BatchReductionResult) -> list[PumpAggregateEntry]:
        return [e for e in reduction.channels if e.valid_count > 0 and e.sum_weight > _ZERO]

    @staticmethod
    def _reference_digest(entries: list[PumpAggregateEntry]) -> str:
        payload = "|".join(
            f"{e.key.window_id}:{e.key.beam_id}:{e.key.pump_slot}" for e in sorted(entries, key=lambda e: e.key)
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _build_scoreboard(
        self, entries: list[PumpAggregateEntry], min_std: Decimal
    ) -> dict[str, _ReferenceStats]:
        """Summarise the reference population per beam in O(n log n) for the whole batch."""
        grouped: dict[str, list[Decimal]] = {}
        for entry in entries:
            grouped.setdefault(entry.key.beam_id, []).append(entry.mean_scaled_dp)

        board: dict[str, _ReferenceStats] = {}
        for beam, values in grouped.items():
            ordered = sorted(values)
            ref = _median(ordered)
            deviations = sorted(abs(value - ref) for value in values)
            mad = _median(deviations)
            spread = max(mad * _MAD_SCALE, min_std)
            board[beam] = _ReferenceStats(ref, spread, len(values))
        return board

    @staticmethod
    def _global_reference(entries: list[PumpAggregateEntry]) -> Decimal:
        total_weight = _ZERO
        total_scaled = _ZERO
        for entry in entries:
            total_weight += entry.sum_weight
            total_scaled += entry.sum_scaled_dp
        if total_weight <= _ZERO:
            return _ZERO
        return total_scaled / total_weight

    @staticmethod
    def _fallback_spread(board: dict[str, _ReferenceStats], resolved: SpinRuleVersion) -> Decimal:
        floor = resolved.min_scale_guard if resolved.min_scale_guard > _ZERO else Decimal("0.2500")
        return max(next((s.spread for s in board.values() if s.count >= 3), _ZERO), floor)

    def _classify(
        self,
        entry: PumpAggregateEntry,
        reference_entries: list[PumpAggregateEntry],
        board: dict[str, _ReferenceStats],
        global_ref: Decimal,
        slot_weight: Decimal,
        resolved: SpinRuleVersion,
    ) -> tuple[str, Decimal, Decimal, str, Decimal, str]:
        """Return ``(action, downweight, clog_score, reason, deviation_z, reference_scope)``."""
        clog_score = (abs(entry.mean_scaled_dp) * abs(slot_weight)).quantize(_QUANT_4)
        beam_stats = board.get(entry.key.beam_id)
        if beam_stats is not None and beam_stats.count >= 3:
            peer_ref = beam_stats.ref
            spread_ref = beam_stats.spread
            scope = _SCOPE_SAME_BEAM
        else:
            peer_ref = global_ref
            spread_ref = self._fallback_spread(board, resolved)
            scope = _SCOPE_GLOBAL
        deviation_z = (abs(entry.mean_scaled_dp - peer_ref) / spread_ref).quantize(_QUANT_4)
        channel_std = (
            entry.variance_scaled_dp.sqrt() if entry.variance_scaled_dp > _ZERO else Decimal("0")
        )

        is_outlier_spike = (
            len(reference_entries) >= 3
            and deviation_z >= resolved.outlier_shard_ratio
            and channel_std >= resolved.warn_dp_z
        )
        if is_outlier_spike:
            return "QUARANTINED", _QUARANTINE_WEIGHT, clog_score, "outlier_pump_shard_spike", deviation_z, scope
        if clog_score >= resolved.replace_pack_dp_z:
            if entry.valid_count >= _MIN_REPLACE_EVIDENCE or clog_score >= (
                resolved.replace_pack_dp_z * _SPARSE_REPLACE_MARGIN
            ):
                return "REPLACE_PACK", _ONE, clog_score, "sustained_filter_pack_dp_exceeded", deviation_z, scope
            if clog_score >= resolved.warn_dp_z:
                return "WARN_WATCH", _ONE, clog_score, "insufficient_sample_evidence_for_replace", deviation_z, scope
            return "NORMAL", _ONE, clog_score, "sparse_reading_within_nominal_envelope", deviation_z, scope
        if clog_score >= resolved.warn_dp_z:
            return "WARN_WATCH", _ONE, clog_score, "gradual_pack_buildup_tail_preserved", deviation_z, scope
        return "NORMAL", _ONE, clog_score, "within_nominal_dp_envelope", deviation_z, scope

    def _refine_reference(
        self,
        entries: list[PumpAggregateEntry],
        weights: DecayWeightVector,
        resolved: SpinRuleVersion,
    ) -> tuple[list[PumpAggregateEntry], frozenset[PumpChannelKey]]:
        """Iteratively grow the healthy population until the isolated set is stable."""
        isolated: frozenset[PumpChannelKey] = frozenset()
        reference = entries
        with localcontext() as ctx:
            ctx.prec = _PREC
            ctx.rounding = ROUND_HALF_EVEN
            min_std = max(resolved.min_scale_guard, Decimal("0.2500"))
            for _ in range(_MAX_REFINE_ITERATIONS):
                reference = [e for e in entries if e.key not in isolated]
                if not reference:
                    reference = entries
                board = self._build_scoreboard(reference, min_std)
                global_ref = self._global_reference(reference)
                newly_isolated: set[PumpChannelKey] = set()
                for entry in entries:
                    slot_weight = weights.slot_decay_weights.get(entry.key.pump_slot, _ONE)
                    action, _, _, _, _, _ = self._classify(
                        entry, reference, board, global_ref, slot_weight, resolved
                    )
                    if action in _ISOLATING_ACTIONS:
                        newly_isolated.add(entry.key)
                if frozenset(newly_isolated) == isolated:
                    break
                isolated = frozenset(newly_isolated)
            # Final population for the stable isolated set.
            reference = [e for e in entries if e.key not in isolated]
        return reference, isolated

    def evaluate(
        self,
        reduction: BatchReductionResult,
        weights: DecayWeightVector,
        rule: SpinRuleVersion | None = None,
        *,
        reference_reduction: BatchReductionResult | None = None,
        isolate_keys: frozenset[PumpChannelKey] | set[PumpChannelKey] | None = None,
    ) -> ManifoldDecision:
        resolved = self._resolve_rule(reduction.batch_id, reduction.rule_version, rule)
        verdicts: list[PumpClogVerdict] = []
        replace_slots: list[str] = []
        warn_slots: list[str] = []
        quarantined_slots: list[str] = []

        valid_entries = self._valid_entries(reduction)

        with localcontext() as ctx:
            ctx.prec = _PREC
            ctx.rounding = ROUND_HALF_EVEN
            min_std = max(resolved.min_scale_guard, Decimal("0.2500"))

            if reference_reduction is not None or isolate_keys is not None:
                source = reference_reduction if reference_reduction is not None else reduction
                excluded = frozenset(isolate_keys or ())
                reference = [e for e in self._valid_entries(source) if e.key not in excluded]
                reference_key_set = frozenset(e.key for e in reference)
                isolated = frozenset(e.key for e in valid_entries if e.key not in reference_key_set)
            else:
                reference, isolated = self._refine_reference(valid_entries, weights, resolved)

            board = self._build_scoreboard(reference, min_std)
            global_ref = self._global_reference(reference)

            for entry in reduction.channels:
                slot_id = f"{entry.key.beam_id}:{entry.key.pump_slot}"
                if entry.valid_count <= 0 or entry.sum_weight <= _ZERO:
                    verdicts.append(
                        PumpClogVerdict(
                            window_id=entry.key.window_id,
                            beam_id=entry.key.beam_id,
                            pump_slot=entry.key.pump_slot,
                            action="NO_VALID_SAMPLES",
                            clog_score=_ZERO,
                            downweight_factor=_ZERO,
                            deviation_z=_ZERO,
                            valid_count=0,
                            reason="all_slots_masked_or_isolated",
                        )
                    )
                    continue

                slot_weight = weights.slot_decay_weights.get(entry.key.pump_slot, _ONE)
                action, downweight, clog_score, reason, deviation_z, scope = self._classify(
                    entry, reference, board, global_ref, slot_weight, resolved
                )

                if action == "REPLACE_PACK":
                    replace_slots.append(slot_id)
                elif action == "QUARANTINED":
                    quarantined_slots.append(slot_id)
                elif action == "WARN_WATCH":
                    warn_slots.append(slot_id)

                verdicts.append(
                    PumpClogVerdict(
                        window_id=entry.key.window_id,
                        beam_id=entry.key.beam_id,
                        pump_slot=entry.key.pump_slot,
                        action=action,
                        clog_score=clog_score,
                        downweight_factor=downweight,
                        deviation_z=deviation_z,
                        valid_count=entry.valid_count,
                        reason=reason,
                        reference_scope=scope,
                    )
                )

        if replace_slots:
            overall = "REPLACE_REQUIRED"
        elif quarantined_slots or warn_slots:
            overall = "ATTENTION_REQUIRED"
        else:
            overall = "NOMINAL"

        isolate_slot_ids = tuple(
            sorted({f"{e.key.beam_id}:{e.key.pump_slot}" for e in valid_entries if e.key in isolated})
        )
        return ManifoldDecision(
            batch_id=reduction.batch_id,
            rule_version=resolved.version,
            overall_status=overall,
            replace_pack_slots=tuple(sorted(set(replace_slots))),
            warn_slots=tuple(sorted(set(warn_slots))),
            quarantined_slots=tuple(sorted(set(quarantined_slots))),
            verdicts=tuple(verdicts),
            healthy_reference_keys=tuple(e.key for e in sorted(reference, key=lambda e: e.key)),
            healthy_reference_digest=self._reference_digest(reference),
            isolate_slots=isolate_slot_ids,
        )
