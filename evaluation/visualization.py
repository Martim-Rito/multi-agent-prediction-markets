import matplotlib.pyplot as plt
import numpy as np


class Visualizer:

    def __init__(self):
        pass

    # ----------------------------------------- #
    # Wealth over time (adaptive vs baseline)
    # ----------------------------------------- #

    def mean_time_series(self, series_list):
        max_len = max(len(s) for s in series_list)

        padded = np.full((len(series_list), max_len), np.nan)

        for i, series in enumerate(series_list):
            padded[i, :len(series)] = series

        return np.nanmean(padded, axis=0)


    def plot_wealth_over_time(
        self,
        adaptive_series,
        baseline_series,
        label_adaptive="Adaptive",
        label_baseline="Baseline"
    ):
        """
        adaptive_series: list of runs (each run is a list of wealth over time)
        baseline_series: list of runs (each run is a list of wealth over time)
        """

        adaptive_mean = self.mean_time_series(adaptive_series)
        baseline_mean = self.mean_time_series(baseline_series)

        plt.figure(figsize=(10, 5))

        plt.plot(adaptive_mean, label=label_adaptive)
        plt.plot(baseline_mean, label=label_baseline)

        plt.title("Wealth Over Time (Averaged Across Runs)")
        plt.xlabel("Tick")
        plt.ylabel("Average Wealth")

        plt.legend()
        plt.grid(True)
        plt.show()

    # ----------------------------------------- #
    # Price evolution (4 lines: good/bad × 0/1)
    # ----------------------------------------- #

    def plot_price_evolution(
        self,
        good_info_event1,
        bad_info_event1,
        good_info_event0,
        bad_info_event0
    ):
        """
        Each input:
        - list of runs
        - each run is a list of avg prices over time
        """


        good_event1_mean = self.mean_time_series(good_info_event1)
        bad_event1_mean = self.mean_time_series(bad_info_event1)
        good_event0_mean = self.mean_time_series(good_info_event0)
        bad_event0_mean = self.mean_time_series(bad_info_event0)

        plt.figure(figsize=(10, 5))

        plt.plot(good_event1_mean, label="Good Info - Outcome 1")
        plt.plot(bad_event1_mean, label="Bad Info - Outcome 1")
        plt.plot(good_event0_mean, label="Good Info - Outcome 0")
        plt.plot(bad_event0_mean, label="Bad Info - Outcome 0")

        plt.title("Events Market Price Evolution Over Time (Averaged Across Runs)")
        plt.xlabel("Tick")
        plt.ylabel("Average Market Price")

        plt.legend()
        plt.grid(True)
        plt.show()

    # ----------------------------------------- #
    # Boxplot: total wealth final (good vs bad)
    # ----------------------------------------- #

    def boxplot_final_wealth(self, good_info, bad_info):
        """
        good_info: list of final wealth per run
        bad_info: list of final wealth per run
        """

        plt.figure(figsize=(6, 5))

        plt.boxplot([good_info, bad_info], labels=["Good Info", "Bad Info"])

        plt.title("Final Wealth Distribution")
        plt.ylabel("Wealth")

        plt.grid(True)
        plt.show()

    # ----------------------------------------- #
    # Boxplot: relative wealth (adaptive vs baseline)
    # ----------------------------------------- #

    def boxplot_relative_wealth(self, adaptive, baseline):
        """
        adaptive: list of relative wealth per run
        baseline: list of relative wealth per run
        """

        plt.figure(figsize=(6, 5))

        plt.boxplot([adaptive, baseline], labels=["Adaptive", "Baseline"])

        plt.title("Relative Wealth (Final - Initial) / Initial")
        plt.ylabel("Relative Change")

        plt.grid(True)
        plt.show()

    # ----------------------------------------- #
    # Boxplot: final wealth adaptive vs baseline
    # ----------------------------------------- #

    def boxplot_final_adaptive_vs_baseline(self, adaptive_final, baseline_final):
        """
        adaptive_final: list of final wealth per run
        baseline_final: list of final wealth per run
        """

        plt.figure(figsize=(6, 5))

        plt.boxplot([adaptive_final, baseline_final], labels=["Adaptive", "Baseline"])

        plt.title("Final Wealth: Adaptive vs Baseline")
        plt.ylabel("Wealth")

        plt.grid(True)
        plt.show()
        
    # ----------------------------------------- #
    # Boxplot: prediction error (good vs bad)
    # ----------------------------------------- #

    def boxplot_prediction_error(self, good_info_prediction_error, bad_info_prediction_error):

        plt.figure(figsize=(7, 5))

        plt.boxplot(
            [
                good_info_prediction_error,
                bad_info_prediction_error
            ],
            labels=["Good Info", "Bad Info"]
        )

        plt.title("Prediction Error by Information Scenario")
        plt.ylabel("Average |Market Price - Outcome|")
        plt.grid(True)
        plt.show()

    # ----------------------------------------- #
    # Boxplot: convergence rate (good vs bad)
    # ----------------------------------------- #

    def boxplot_convergence_rate(self, good_info_convergence_rate, bad_info_convergence_rate):
        plt.figure(figsize=(7, 5))

        plt.boxplot(
            [
                good_info_convergence_rate,
                bad_info_convergence_rate
            ],
            labels=["Good Info", "Bad Info"]
        )

        plt.title("Convergence Rate by Information Scenario")
        plt.ylabel("Fraction of Events Converged")
        plt.grid(True)
        plt.show()