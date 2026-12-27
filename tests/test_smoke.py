"""Smoke tests added for the portfolio version of the project.

They check basic invariants of the simulation (termination, zero-sum wealth,
value ranges) and that the evaluation metrics run on generated data. They do
not validate the model against the reference paper, and they were not part of
the original course submission.

Run from the repository root:  python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from market import PredictionMarketModel  # noqa: E402
from trader import AdaptiveTrader, BaselineTrader  # noqa: E402
from evaluation.metrics import MetricsComputer  # noqa: E402

SOURCES = {
    "Good": {"arrival_rate": 3, "precision": 0.9, "impact_variance": 0.1},
    "Bad": {"arrival_rate": 5, "precision": 0.3, "impact_variance": 0.1},
}


def run_model(seed=1, n_agents=10, n_events=12):
    np.random.seed(seed)  # the market draws news counts from numpy's global RNG
    model = PredictionMarketModel(
        n_agents=n_agents, adaptive_ratio=0.5, n_events=n_events, ticks_per_day=5,
        info_source_config=SOURCES, event_gen_prob=0.6,
        event_duration_range=(3, 6), seed=seed,
    )
    start = sum(a.wealth for a in model.agents)
    steps = 0
    while model.running and steps < 10_000:
        model.step()
        steps += 1
    return model, start, steps


class SimulationInvariants(unittest.TestCase):
    def test_terminates_and_resolves_every_event(self):
        model, _, steps = run_model()
        self.assertFalse(model.running)
        self.assertLess(steps, 10_000)
        self.assertEqual(len(model.finished_events), 12)
        self.assertEqual(len(model.active_events), 0)

    def test_agent_mix_follows_adaptive_ratio(self):
        model, _, _ = run_model()
        self.assertEqual(sum(isinstance(a, AdaptiveTrader) for a in model.agents), 5)
        self.assertEqual(sum(isinstance(a, BaselineTrader) for a in model.agents), 5)

    def test_market_is_zero_sum(self):
        model, start, _ = run_model()
        end = sum(a.wealth for a in model.agents)
        self.assertAlmostEqual(start, end, delta=1e-6 * max(1.0, start))

    def test_prices_and_reliabilities_stay_in_unit_interval(self):
        model, _, _ = run_model()
        for day in model.daily_prices:
            for prices in day.values():
                for p in prices.values():
                    if p is not None:
                        self.assertTrue(0.0 <= p <= 1.0)
        for agent in model.agents:
            for r in agent.reliabilities.values():
                self.assertTrue(0.0 <= r <= 1.0)

    def test_same_seeds_give_same_run(self):
        a, _, _ = run_model(seed=7)
        b, _, _ = run_model(seed=7)
        wa = sorted(round(x.wealth, 9) for x in a.agents)
        wb = sorted(round(x.wealth, 9) for x in b.agents)
        self.assertEqual(wa, wb)


class Metrics(unittest.TestCase):
    def test_metrics_run_on_collected_data(self):
        model, _, _ = run_model()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.csv")
            model.datacollector.get_model_vars_dataframe().to_csv(path)
            m = MetricsComputer(path, model.finished_events)
            self.assertTrue(0.0 <= m.average_prediction_error() <= 1.0)
            self.assertTrue(0.0 <= m.convergence_rate() <= 1.0)
            self.assertGreaterEqual(m.average_price_variance(), 0.0)
            total = m.average_final_adaptive_wealth() + m.average_final_baseline_wealth()
            self.assertAlmostEqual(total, 2 * m.average_final_wealth(), delta=0.05)


if __name__ == "__main__":
    unittest.main()
