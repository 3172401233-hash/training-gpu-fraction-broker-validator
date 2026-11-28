"""Unit tests for the GPU fraction broker (no real GPU required)."""

import threading
import unittest

from fraction_broker import FractionBroker, GPU, Task


def make_broker(cards_per_node=2, nodes=("n0", "n1"), mps_quota=4, oversell=1.0):
    broker = FractionBroker()
    for node in nodes:
        for i in range(cards_per_node):
            broker.add_gpu(
                GPU(
                    gpu_id="%s-g%d" % (node, i),
                    node=node,
                    mps_quota=mps_quota,
                    oversell=oversell,
                )
            )
    return broker


class TestBasicAllocation(unittest.TestCase):
    def test_fraction_packing(self):
        broker = make_broker(cards_per_node=1, nodes=("n0",))
        self.assertTrue(broker.submit(Task("t1", 0.4)))
        self.assertTrue(broker.submit(Task("t2", 0.6)))
        report = broker.report()
        self.assertAlmostEqual(report["unused_fraction"]["n0-g0"], 0.0)
        # A third task no longer fits and must queue.
        self.assertFalse(broker.submit(Task("t3", 0.1)))
        self.assertEqual(report["queued"] or broker.report()["queued"], ["t3"])

    def test_small_tasks_merge_on_shared_card(self):
        broker = make_broker(cards_per_node=2, nodes=("n0",))
        broker.submit(Task("s1", 0.1))
        broker.submit(Task("s2", 0.1))
        broker.submit(Task("s3", 0.1))
        allocs = broker.report()["allocations"]
        cards = {allocs[t][0][0] for t in ("s1", "s2", "s3")}
        self.assertEqual(len(cards), 1, "small tasks should share one card")

    def test_indivisible_kernel_single_card(self):
        broker = make_broker(cards_per_node=2, nodes=("n0",))
        broker.submit(Task("big", 0.7, indivisible=True))
        allocs = broker.report()["allocations"]["big"]
        self.assertEqual(len(allocs), 1)
        # 0.5 cannot fit beside 0.7 on one card but fits on the other.
        self.assertFalse(broker.submit(Task("half", 0.5, indivisible=True))
                         and allocs[0][0] == broker.report()["allocations"]["half"][0][0])

    def test_tensor_shards_same_node(self):
        broker = make_broker(cards_per_node=2, nodes=("n0", "n1"))
        self.assertTrue(broker.submit(Task("tp", 0.8, tensor_shards=2)))
        allocs = broker.report()["allocations"]["tp"]
        self.assertEqual(len(allocs), 2)
        nodes = {gid.split("-")[0] for gid, _ in allocs}
        self.assertEqual(len(nodes), 1, "shards must be co-located on one node")
        for _, frac in allocs:
            self.assertAlmostEqual(frac, 0.4)

    def test_invalid_fraction_rejected(self):
        with self.assertRaises(ValueError):
            Task("bad", 1.5)
        with self.assertRaises(ValueError):
            Task("bad2", 0.0)


class TestMpsQuota(unittest.TestCase):
    def test_quota_blocks_without_oversell(self):
        broker = make_broker(cards_per_node=1, nodes=("n0",), mps_quota=2)
        broker.submit(Task("a", 0.1))
        broker.submit(Task("b", 0.1))
        # Fraction capacity remains, but MPS slots are exhausted.
        self.assertFalse(broker.submit(Task("c", 0.1)))

    def test_oversell_allows_extra_clients(self):
        broker = make_broker(cards_per_node=1, nodes=("n0",), mps_quota=2,
                             oversell=2.0)
        for name in ("a", "b", "c", "d"):
            self.assertTrue(broker.submit(Task(name, 0.1)), name)
        self.assertFalse(broker.submit(Task("e", 0.1)))
        report = broker.report()
        self.assertEqual(report["oversold_gpus"], ["n0-g0"])
        self.assertEqual(report["mps_usage"]["n0-g0"], (4, 4))

    def test_strict_task_uses_hard_quota_only(self):
        broker = make_broker(cards_per_node=1, nodes=("n0",), mps_quota=2,
                             oversell=2.0)
        broker.submit(Task("a", 0.1))
        broker.submit(Task("b", 0.1))
        broker.submit(Task("c", 0.1))  # occupies an oversold slot
        # Strict task cannot use oversold slots; hard quota is full.
        self.assertFalse(broker.submit(Task("s", 0.1, strict_mps=True)))


class TestCancelAndReclaim(unittest.TestCase):
    def test_cancel_returns_fraction(self):
        broker = make_broker(cards_per_node=1, nodes=("n0",))
        broker.submit(Task("t1", 0.6))
        broker.submit(Task("t2", 0.4))
        actions = broker.cancel("t1")
        self.assertEqual(actions[0].kind, "release")
        report = broker.report()
        self.assertAlmostEqual(report["unused_fraction"]["n0-g0"], 0.6)
        self.assertNotIn("t1", report["allocations"])

    def test_cancel_wakes_queued_task(self):
        broker = make_broker(cards_per_node=1, nodes=("n0",))
        broker.submit(Task("t1", 0.9))
        self.assertFalse(broker.submit(Task("t2", 0.5)))
        broker.cancel("t1")
        report = broker.report()
        self.assertIn("t2", report["allocations"])
        self.assertEqual(report["queued"], [])

    def test_cancel_queued_task(self):
        broker = make_broker(cards_per_node=1, nodes=("n0",))
        broker.submit(Task("t1", 1.0))
        broker.submit(Task("t2", 0.5))
        broker.cancel("t2")
        self.assertEqual(broker.report()["queued"], [])

    def test_cancel_unknown_raises(self):
        broker = make_broker()
        with self.assertRaises(KeyError):
            broker.cancel("nope")


class TestConcurrency(unittest.TestCase):
    def test_concurrent_submits_never_overallocate(self):
        broker = make_broker(cards_per_node=4, nodes=("n0",), mps_quota=64)
        errors = []

        def worker(idx):
            try:
                broker.submit(Task("t%03d" % idx, 0.1))
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(80)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        # 4 cards * 1.0 = 4.0 total; 80 * 0.1 = 8.0 requested.
        report = broker.report()
        placed = sum(len(v) for v in report["allocations"].values())
        self.assertEqual(placed, 40)
        self.assertEqual(len(report["queued"]), 40)
        for free in report["unused_fraction"].values():
            self.assertGreaterEqual(free, 0.0)

    def test_concurrent_submit_and_cancel(self):
        broker = make_broker(cards_per_node=2, nodes=("n0",), mps_quota=64)
        for i in range(10):
            broker.submit(Task("keep%d" % i, 0.1))

        def submitter():
            for i in range(20):
                broker.submit(Task("x%d" % i, 0.15))

        def canceller():
            for i in range(10):
                broker.cancel("keep%d" % i)

        threads = [threading.Thread(target=submitter),
                   threading.Thread(target=canceller)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        # Invariant: no card exceeds 1.0 fraction after the race.
        for gpu in broker.gpus.values():
            self.assertLessEqual(gpu.used, 1.0 + 1e-9)
            self.assertGreaterEqual(gpu.free, 0.0)


class TestFragmentation(unittest.TestCase):
    def test_defrag_consolidates_small_tasks(self):
        broker = make_broker(cards_per_node=3, nodes=("n0",), mps_quota=3)
        # Force scatter: big tasks occupy every card, MPS quota of 2
        # pushes each small task onto a different card.
        broker.submit(Task("L1", 0.5))
        broker.submit(Task("L2", 0.5))
        broker.submit(Task("L3", 0.5))
        broker.submit(Task("s1", 0.1))
        broker.submit(Task("s2", 0.1))
        broker.submit(Task("s3", 0.1))
        broker.cancel("L1")
        broker.cancel("L2")
        broker.cancel("L3")
        # s1..s3 sit on three different cards; defrag should merge them.
        actions = broker.defragment()
        allocs = broker.report()["allocations"]
        cards = {allocs[t][0][0] for t in ("s1", "s2", "s3")}
        self.assertEqual(len(cards), 1)
        self.assertTrue(any(a.kind == "defrag-move" for a in actions))

    def test_fragmentation_queues_large_task_then_recovers(self):
        broker = make_broker(cards_per_node=2, nodes=("n0",))
        broker.submit(Task("a", 0.6))
        broker.submit(Task("b", 0.6))
        # Total free is 0.8 but no single card can hold 0.7.
        self.assertFalse(broker.submit(Task("big", 0.7)))
        broker.cancel("a")
        report = broker.report()
        self.assertIn("big", report["allocations"])


class TestNodeFailureAndMigration(unittest.TestCase):
    def test_node_failure_migrates_victims(self):
        broker = make_broker(cards_per_node=1, nodes=("n0", "n1"))
        broker.submit(Task("t1", 0.5))
        actions = broker.fail_node("n0")
        kinds = [a.kind for a in actions]
        self.assertIn("node-offline", kinds)
        self.assertIn("release", kinds)
        self.assertIn("migrate", kinds)
        allocs = broker.report()["allocations"]["t1"]
        self.assertEqual(allocs[0][0], "n1-g0")
        self.assertNotIn("n0-g0", broker.report()["unused_fraction"])

    def test_node_failure_requeues_when_no_capacity(self):
        broker = make_broker(cards_per_node=1, nodes=("n0", "n1"))
        broker.submit(Task("t1", 0.9))
        broker.submit(Task("t2", 0.9))
        broker.fail_node("n0")
        report = broker.report()
        # One task was evicted; the survivor keeps n1, victim requeues.
        self.assertEqual(len(report["queued"]), 1)
        kinds = [a[0] for a in report["recovery_actions"]]
        self.assertIn("requeue", kinds)

    def test_manual_migrate_to_node(self):
        broker = make_broker(cards_per_node=1, nodes=("n0", "n1"))
        broker.submit(Task("t1", 0.5))
        self.assertTrue(broker.migrate("t1", target_node="n1"))
        allocs = broker.report()["allocations"]["t1"]
        self.assertEqual(allocs[0][0], "n1-g0")

    def test_migrate_to_full_target_falls_back(self):
        broker = make_broker(cards_per_node=1, nodes=("n0", "n1"))
        broker.submit(Task("t1", 0.5))
        broker.submit(Task("t2", 0.9))
        # t1 wants n1 but t2 already uses 0.9 there; t1 keeps running
        # on its original card instead of being dropped.
        self.assertFalse(broker.migrate("t1", target_node="n1"))
        allocs = broker.report()["allocations"]["t1"]
        self.assertEqual(allocs[0][0], "n0-g0")


if __name__ == "__main__":
    unittest.main()
