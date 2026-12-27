from market import PredictionMarketModel

N_AGENTS = 4
N_EVENTS = 500
TICKS_PER_DAY = 5

INFO_SOURCE_CONFIG = {
    "Good": {"arrival_rate": 3, "precision": 0.9, "impact_variance": 0.1},
    "Bad": {"arrival_rate": 7, "precision": 0.3, "impact_variance": 0.5}
}

def main():
    model = PredictionMarketModel(
        n_agents=N_AGENTS,
        adaptive_ratio=0.5,
        n_events=N_EVENTS,
        ticks_per_day=TICKS_PER_DAY,
        info_source_config=INFO_SOURCE_CONFIG,
        event_gen_prob=1,
        event_duration_range=(3, 3),
        debug=True
    )

    print("=== START SIMULATION ===")
    print(f"{N_AGENTS} Agents | {N_EVENTS} Events | {len(INFO_SOURCE_CONFIG)} Information Sources\n")

    for info_source_id, info_source in INFO_SOURCE_CONFIG.items():
        print(
            f"{info_source_id} Info Source: "
            f"precision={info_source['precision']} | "
            f"arrival rate={info_source['arrival_rate']} | "
            f"impact variance={info_source['impact_variance']}"
        )

        for agent in model.agents:
            agent_type = agent.__class__.__name__

            print(
                f"\tAgent {agent.unique_id} ({agent_type}): "
                f"availability={agent.availabilities[info_source_id]} | "
                f"reliability={agent.reliabilities[info_source_id]:.2f}"
            )

    print("\nInitial Wealth:")
    for agent in model.agents:
        agent_type = agent.__class__.__name__

        print(
            f"\tAgent {agent.unique_id} ({agent_type}): "
            f"wealth={agent.wealth:.2f}$| risk={agent.risk}"
        )

    while model.running:
        if model.is_start_of_day:
            print(f"\nDay {model.today}:")
        model.step()

    print("\n=== END SIMULATION ===")

    print("\nFinal Wealth:")
    for agent in model.agents:
        agent_type = agent.__class__.__name__

        print(
            f"\tAgent {agent.unique_id} ({agent_type}): "
            f"wealth={agent.wealth:.2f}$"
        )

if __name__ == "__main__":
    main()