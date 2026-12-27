import pandas as pd
import ast
import numpy as np


class MetricsComputer:

    def __init__(self, model_csv, event_data):
        self.model_df = pd.read_csv(model_csv)
        self.event_data = event_data

    # ----------------------------------------- #
    # Implementation of wealth-based metrics
    # ----------------------------------------- #

    # Step helpers

    def get_final_step(self):
        return self.model_df["Tick"].max()

    def get_initial_step(self):
        return self.model_df["Tick"].min()

    def get_model_row_at_step(self, step):
        df = self.model_df[self.model_df["Tick"] == step]
        if df.empty:
            raise ValueError(f"No data found for step {step}")
        return df.iloc[0]

    # Generic helpers 

    def get_avg_wealth(self, step):
        row = self.get_model_row_at_step(step)
        return row["Average Wealth"]

    def get_avg_adaptive_wealth(self, step):
        row = self.get_model_row_at_step(step)
        return row["Average Adaptive Wealth"]

    def get_avg_baseline_wealth(self, step):
        row = self.get_model_row_at_step(step)
        return row["Average Baseline Wealth"]

    # Final wealth metrics

    def average_final_wealth(self):
        return self.get_avg_wealth(self.get_final_step())

    def average_final_adaptive_wealth(self):
        return self.get_avg_adaptive_wealth(self.get_final_step())

    def average_final_baseline_wealth(self):
        return self.get_avg_baseline_wealth(self.get_final_step())

    # Initial wealth metrics

    def average_start_adaptive_wealth(self):
        return self.get_avg_adaptive_wealth(self.get_initial_step())

    def average_start_baseline_wealth(self):
        return self.get_avg_baseline_wealth(self.get_initial_step())

    # Relative metrics

    def average_relative_adaptive_wealth(self):
        start = self.average_start_adaptive_wealth()
        end = self.average_final_adaptive_wealth()
        
        if start == 0:
            return None
        return (end - start) / abs(start)


    def average_relative_baseline_wealth(self):
        start = self.average_start_baseline_wealth()
        end = self.average_final_baseline_wealth()

        if start == 0:
            return None
        return (end - start) / abs(start)

    # ----------------------------------------- #
    # Implementation of price-based metrics
    # ----------------------------------------- #

    # Parse market prices at a given step
    def get_market_prices_at_step(self, step):
        row = self.get_model_row_at_step(step)
        prices = row["Market Prices"]

        if isinstance(prices, str):
            prices = ast.literal_eval(prices)

        return prices
    
    # Compute average variance of market prices across events

    def average_price_variance(self):
        """
        Computes:
        - variance per event over its full lifetime
        - then averages across all events
        """

        event_series = {eid: [] for eid in self.event_data.keys()}

        for _, row in self.model_df.iterrows():
            prices = row["Market Prices"]

            if isinstance(prices, str):
                prices = ast.literal_eval(prices)

            for eid, price in prices.items():
                eid_int = int(eid.split(" ")[1])

                if eid_int in event_series:
                    event_series[eid_int].append(price)

        variances = []

        for eid, series in event_series.items():
            if len(series) > 1:
                variances.append(np.var(series))

        return np.mean(variances) if len(variances) > 0 else None
    
    # Compute convergence speed of market prices to event outcomes

    def convergence_rate(self, eps=0.1):
        """
        Fraction of events that converged at least once:
        |market_price - outcome| < eps
        """

        event_prices = {eid: [] for eid in self.event_data.keys()}

        for _, row in self.model_df.iterrows():
            prices = row["Market Prices"]

            if isinstance(prices, str):
                prices = ast.literal_eval(prices)

            for eid, price in prices.items():
                eid_int = int(eid.split(" ")[1])

                if eid_int in event_prices:
                    event_prices[eid_int].append(price)

        converged = 0
        total = 0

        for eid, series in event_prices.items():
            if len(series) == 0:
                continue

            total += 1
            outcome = self.event_data[eid]["outcome"]

            if any(abs(price - outcome) < eps for price in series):
                converged += 1

        return converged / total if total > 0 else None

    def average_convergence_speed(self, eps=0.1):
        """
        For each event:
        - compute time until |price - outcome| < eps
        - average over all events
        """

        event_prices = {eid: [] for eid in self.event_data.keys()}

        # build time series per event
        for _, row in self.model_df.iterrows():
            prices = row["Market Prices"]

            if isinstance(prices, str):
                prices = ast.literal_eval(prices)

            for eid, price in prices.items():
                eid_int = int(eid.split(" ")[1])

                if eid_int in event_prices:
                    event_prices[eid_int].append(price)

        convergence_times = []

        for eid, series in event_prices.items():
            outcome = self.event_data[eid]["outcome"]

            for t, price in enumerate(series):
                if abs(price - outcome) < eps:
                    convergence_times.append(t)
                    break

        return np.mean(convergence_times) if len(convergence_times) > 0 else None
    
    # Compute average prediction error across all events and time steps
    
    def average_prediction_error(self):
        """
        Computes the average absolute prediction error:
        |market_price - outcome|
        across all active event prices.
        """

        errors = []

        for _, row in self.model_df.iterrows():
            prices = row["Market Prices"]

            if isinstance(prices, str):
                prices = ast.literal_eval(prices)

            for eid, price in prices.items():
                eid_int = int(eid.split(" ")[1])

                if eid_int in self.event_data:
                    outcome = self.event_data[eid_int]["outcome"]
                    errors.append(abs(price - outcome))

        return np.mean(errors) if len(errors) > 0 else None

    # Get events by outcome for price-based metrics
    
    def get_events_by_outcome(self):
        outcome_1 = set()
        outcome_0 = set()

        for eid, data in self.event_data.items():
            if data["outcome"] == 1:
                outcome_1.add(eid)
            else:
                outcome_0.add(eid)

        return outcome_1, outcome_0
    
    # Compute average price of events with outcome 1 over time
    
    def avg_price_outcome_1_over_time(self):
        outcome_1, _ = self.get_events_by_outcome()

        series = []

        for _, row in self.model_df.iterrows():
            prices = row["Market Prices"]

            if isinstance(prices, str):
                prices = ast.literal_eval(prices)

            values = []

            for eid, price in prices.items():
                eid_int = int(eid.split(" ")[1])

                if eid_int in outcome_1:
                    values.append(price)

            series.append(np.mean(values) if len(values) > 0 else np.nan)

        return series
    
    # Compute average price of events with outcome 0 over time
    
    def avg_price_outcome_0_over_time(self):
        _, outcome_0 = self.get_events_by_outcome()

        series = []

        for _, row in self.model_df.iterrows():
            prices = row["Market Prices"]

            if isinstance(prices, str):
                prices = ast.literal_eval(prices)

            values = []

            for eid, price in prices.items():
                eid_int = int(eid.split(" ")[1])

                if eid_int in outcome_0:
                    values.append(price)

            series.append(np.mean(values) if len(values) > 0 else np.nan)

        return series