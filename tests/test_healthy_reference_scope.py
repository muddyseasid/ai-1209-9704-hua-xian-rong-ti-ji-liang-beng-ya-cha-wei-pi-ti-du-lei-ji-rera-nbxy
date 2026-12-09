"""Tests for healthy-pump reference scoping, sparse-reading stability, and concurrent replay."""

from __future__ import annotations

import threading
import unittest
from decimal import Decimal

from spin_pump_reduce.denier_grad_sched import DecayWeightVector
from spin_pump_reduce.melt_scale_guard import MeltScaleGuard
from spin_pump_reduce.pack_clog_gate import PackClogGate
from spin_pump_reduce.pump_decimal_agg import PumpDecimalAggregator
from spin_pump_reduce.pump_reconcile_log import PumpReconcileService
from spin_pump_reduce.spin_version_store import SpinVersionStore
from spin_pump_reduce.spinneret_intake import PumpProbeReading

_BASELINE = 14.5


def _rows(slots: dict[str, float], beam_id: str = "BEAM-A", samples: int = 2) -> list[PumpProbeReading]:
    rows: list[PumpProbeReading] = []
    for slot, delta in slots.items():
        for idx in range(samples):
            rows.append(
                PumpProbeReading(
                    sample_id=f"{slot}-{idx}",
                    beam_id=beam_id,
                    pump_slot=slot,
                    window_epoch=600,
                    ingest_seq=idx,
                    inlet_mpa=4.0,
                    outlet_mpa=4.0 + _BASELINE + delta,
                    melt_temp_c=285.0,
                    intrinsic_visc=0.64,
                )
            )
    return rows


class TestHealthyReferenceScope(unittest.TestCase):
    def _gate(self, rows: list[PumpProbeReading]) -> PackClogGate:
        store = SpinVersionStore(":memory:")
        self.store = store
        rule = store.get_active_rule()
        guard = MeltScaleGuard(store)
        agg = PumpDecimalAggregator(store)
        reduction = agg.reduce_samples(guard.guard_batch(rows, "b-ref", rule=rule).samples, "b-ref", rule.version)
        return rule, reduction

    def test_same_beam_healthy_reference_is_used_for_peer_deviation(self) -> None:
        store = SpinVersionStore(":memory:")
        try:
            rule = store.get_active_rule()
            guard = MeltScaleGuard(store)
            agg = PumpDecimalAggregator(store)
            gate = PackClogGate(store)
            rows = _rows({"P01": 0.2, "P02": 0.2, "P03": 0.2, "P04": 0.2, "P05": 0.2, "P06": 0.2})
            rows += _rows({"P07": 9.0}, samples=1)
            red = agg.reduce_samples(guard.guard_batch(rows, "b-r", rule=rule).samples, "b-r", rule.version)
            decision = gate.evaluate(red, DecayWeightVector(), rule=rule)
            healthy = [v for v in decision.verdicts if v.pump_slot != "P07"]
            self.assertTrue(all(v.action == "NORMAL" for v in healthy))
            self.assertTrue(all(v.reference_scope == "same_beam_healthy_median" for v in healthy))
            clog = [v for v in decision.verdicts if v.pump_slot == "P07"][0]
            self.assertEqual(clog.reference_scope, "same_beam_healthy_median")
        finally:
            store.close()

    def test_clogged_pump_in_other_beam_does_not_bias_healthy_beam(self) -> None:
        store = SpinVersionStore(":memory:")
        try:
            rule = store.get_active_rule()
            guard = MeltScaleGuard(store)
            agg = PumpDecimalAggregator(store)
            gate = PackClogGate(store)
            rows = _rows({"P01": 0.2, "P02": 0.2, "P03": 0.2, "P04": 0.2}, beam_id="BEAM-A")
            rows += _rows({"P01": 0.2, "P02": 0.2, "P03": 0.2, "P04": 0.2}, beam_id="BEAM-B")
            rows += _rows({"P09": 9.0}, beam_id="BEAM-B", samples=3)
            red = agg.reduce_samples(guard.guard_batch(rows, "b-x", rule=rule).samples, "b-x", rule.version)
            decision = gate.evaluate(red, DecayWeightVector(), rule=rule)
            beam_a = [v for v in decision.verdicts if v.beam_id == "BEAM-A"]
            self.assertTrue(all(v.action == "NORMAL" for v in beam_a))
            self.assertEqual(decision.replace_pack_slots, ("BEAM-B:P09",))
            self.assertIn("BEAM-B:P09", decision.isolate_slots)
            self.assertNotIn("BEAM-A:P01", decision.isolate_slots)
        finally:
            store.close()

    def test_sparse_single_reading_never_flip_flops(self) -> None:
        store = SpinVersionStore(":memory:")
        try:
            rule = store.get_active_rule()
            guard = MeltScaleGuard(store)
            agg = PumpDecimalAggregator(store)
            gate = PackClogGate(store)
            actions: set[str] = set()
            for jitter in (-0.35, -0.2, -0.1, 0.0, 0.1, 0.2, 0.35):
                rows = _rows({"P01": 0.2, "P02": 0.2, "P03": 0.2, "P04": 0.2, "P05": 0.2, "P06": 0.2})
                rows += [
                    PumpProbeReading(
                        "SPARSE", "BEAM-A", "P07", 600, 7, 4.0, 4.0 + _BASELINE + 5.2 + jitter, 285.0, 0.64
                    )
                ]
                red = agg.reduce_samples(guard.guard_batch(rows, "b-s", rule=rule).samples, "b-s", rule.version)
                decision = gate.evaluate(red, DecayWeightVector(), rule=rule)
                slot_verdict = [v for v in decision.verdicts if v.pump_slot == "P07"][0]
                actions.add(slot_verdict.action)
            self.assertEqual(actions, {"WARN_WATCH"})
        finally:
            store.close()

    def test_two_consistent_readings_promote_to_replace(self) -> None:
        store = SpinVersionStore(":memory:")
        try:
            rule = store.get_active_rule()
            guard = MeltScaleGuard(store)
            agg = PumpDecimalAggregator(store)
            gate = PackClogGate(store)
            rows = _rows({"P01": 0.2, "P02": 0.2, "P03": 0.2, "P04": 0.2, "P05": 0.2, "P06": 0.2})
            rows += _rows({"P07": 9.0}, samples=2)
            red = agg.reduce_samples(guard.guard_batch(rows, "b-t", rule=rule).samples, "b-t", rule.version)
            decision = gate.evaluate(red, DecayWeightVector(), rule=rule)
            self.assertEqual(decision.replace_pack_slots, ("BEAM-A:P07",))
            self.assertEqual(decision.isolate_slots, ("BEAM-A:P07",))
        finally:
            store.close()


class TestHealthyConsistencyAndConcurrency(unittest.TestCase):
    def _mixed_and_healthy(self) -> tuple[list[PumpProbeReading], list[PumpProbeReading]]:
        mixed = _rows({"P01": 9.0, "P02": 0.2, "P03": 0.2}, samples=3)
        healthy = _rows({"P02": 0.2, "P03": 0.2}, samples=3)
        return mixed, healthy

    def test_mixed_batch_healthy_weights_match_healthy_only_batch(self) -> None:
        mixed, healthy = self._mixed_and_healthy()
        s_mix = SpinVersionStore(":memory:")
        s_ok = SpinVersionStore(":memory:")
        try:
            rep_mix = PumpReconcileService(s_mix).process_batch(
                "mix-batch", mixed, "k-mix", micro_batch_size=3
            )
            rep_ok = PumpReconcileService(s_ok).process_batch(
                "healthy-batch", healthy, "k-ok", micro_batch_size=3
            )
            self.assertEqual(rep_mix.replace_pack_slots, ("BEAM-A:P01",))
            self.assertEqual(rep_ok.overall_status, "NOMINAL")
            mix_weights = DecayWeightVector.from_json(rep_mix.weights_json)
            ok_weights = DecayWeightVector.from_json(rep_ok.weights_json)
            self.assertEqual(mix_weights.base_dp_bias, ok_weights.base_dp_bias)
            self.assertEqual(mix_weights.slope_scaled_dp, ok_weights.slope_scaled_dp)
            self.assertEqual(mix_weights.var_penalty_weight, ok_weights.var_penalty_weight)
            for slot in ("P02", "P03"):
                self.assertEqual(mix_weights.slot_decay_weights[slot], ok_weights.slot_decay_weights[slot])
            self.assertNotIn("P01", mix_weights.slot_decay_weights)
        finally:
            s_mix.close()
            s_ok.close()

    def test_concurrent_same_batch_reports_share_one_committed_result(self) -> None:
        store = SpinVersionStore(":memory:")
        try:
            service = PumpReconcileService(store)
            rows = _rows({"P01": 0.2, "P02": 0.2, "P03": 0.2}, samples=4)
            reports = []
            errors: list[BaseException] = []
            barrier = threading.Barrier(8)

            def _worker() -> None:
                try:
                    barrier.wait(timeout=5)
                    reports.append(service.process_batch("race-batch", rows, "race-key", micro_batch_size=4))
                except BaseException as exc:  # pragma: no cover - failure path
                    errors.append(exc)

            threads = [threading.Thread(target=_worker) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5)
            self.assertEqual(errors, [])
            self.assertEqual(len(reports), 8)
            self.assertEqual({r.weights_json for r in reports}, {reports[0].weights_json})
            self.assertEqual({r.step_index for r in reports}, {reports[0].step_index})
            self.assertEqual(sum(1 for r in reports if not r.replayed), 1)
            self.assertEqual(service.scheduler.step_index, 1)
            self.assertEqual(store.get_policy_snapshot().committed_batch_count, 1)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
