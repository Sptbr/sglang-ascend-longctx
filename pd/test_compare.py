"""Small, synthetic regression tests for the local benchmark comparison."""
import unittest

from compare import compare, slowest, pool


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.details = dict(completed=2, ttfts=[4, 2], itls=[[1], [2, 2]],
                            mean_e2e_latency_ms=5500, mean_ttft_ms=3000)

    def test_slowest_keeps_phases_together(self):
        # The longest TTFT belongs to the shorter request.
        self.assertEqual(slowest(self.details, "case"),
                         dict(longest_e2e_s=6, longest_ttft_s=2, longest_after_first_s=4))

    def test_corrupt_details_fail(self):
        for updates in (dict(completed=1), dict(ttfts=[float("nan"), 2]),
                        dict(itls=[[1], []]), dict(itls=[[1], [-2, 6]]),
                        dict(mean_e2e_latency_ms=4500), dict(mean_ttft_ms=3500)):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                slowest({**self.details, **updates}, "case")

    @staticmethod
    def run_for(seconds, tpot=10):
        return {(64, 512, 8, 8, 7): dict(n=8, seconds=seconds, rate=4096/seconds,
                                        e2e_s=30, ttft_s=20, tpot_ms=tpot,
                                        p95_e2e_s=32, p95_ttft_s=22, p95_tpot_ms=tpot)}

    def test_slack_sign_and_independent_latency_limit(self):
        for seconds, tpot, passed in ((39, 10, 1), (41, 10, 0), (39, 31, 0)):
            with self.subTest(seconds=seconds, tpot=tpot):
                pairs, _ = compare(self.run_for(52), self.run_for(seconds, tpot))
                self.assertEqual(pairs[0]["pass30"], passed)
                self.assertAlmostEqual(pairs[0]["limit30_s"], 40)
                self.assertAlmostEqual(pairs[0]["slack30_s"], 40-seconds)
                self.assertAlmostEqual(pairs[0]["slack30_pct"], 100*(40-seconds)/seconds)

    def test_pool_unequal_lengths_and_counts(self):
        first = compare(self.run_for(52), self.run_for(40))[0][0]
        second = dict(first, n=16, out=1024, base_seconds=100, opt_seconds=82,
                      opt_e2e_s=45, pass30=0)
        total, one, refill = pool([first, second])
        self.assertAlmostEqual(total["gain_pct"], 100 * (152 / 122 - 1))
        self.assertAlmostEqual(total["opt_rate"], (4096 + 16384) / 122)
        self.assertEqual(total["opt_e2e_s"], 40)
        self.assertEqual((one["requests"], refill["requests"]), (8, 16))
        self.assertEqual(len(pool([first])), 2)
        with self.assertRaises(ValueError):
            pool([])


if __name__ == "__main__":
    unittest.main()
