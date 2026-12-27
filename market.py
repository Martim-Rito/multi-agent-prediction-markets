import math

import mesa
from trader import BaselineTrader, AdaptiveTrader, Trader
import numpy as np

class PredictionMarketModel(mesa.Model):
    def __init__(
            self,
            n_agents=5,
            adaptive_ratio=0.5,
            n_events=3,
            info_source_config={},
            event_gen_prob=0.3,
            event_duration_range=(5,15),
            ticks_per_day=10,
            seed=None,
            debug=False
    ):
        super().__init__(seed=seed)
        self.debug = debug
        self.ticks_per_day = ticks_per_day
        self.current_tick = 0

        self.n_events = n_events
        self.active_events = {}
        self.finished_events = {}
        self.events_gen_count = 0
        self.event_gen_prob = event_gen_prob
        self.event_duration_range = event_duration_range

        self.info_source_config = info_source_config
        self.adaptive_ratio = adaptive_ratio
        # { event_id: { info_source_id: signal_value } }
        self.daily_news = {}

        # daily_prices[d] = { event_id: {"sell_price": value, "buy_price": value} }
        self.daily_prices = []

        # { event_id: [ { agent, price, quantity }, ... ] }
        self.buy_orders = {}
        self.sell_orders = {}

        # Data Collector
        self.datacollector = mesa.DataCollector(
            model_reporters={
                "Day": lambda m: m.today,
                "Tick": lambda m: m.current_tick,
                "Active Events": lambda m: len(m.active_events),
                "Market Prices": lambda m: {
                    f"Event {eid}": round(ed["market_price"], 4)
                    for eid, ed in m.active_events.items()
                },
                "Average Beliefs": lambda m: {
                    f"Event {eid}": round(
                        sum(a.beliefs[eid] for a in m.agents if eid in a.beliefs) /
                        max(1, len([a for a in m.agents if eid in a.beliefs])),
                        4
                    )
                    for eid in m.active_events.keys()
                },
                "Total Wealth": lambda m: round(sum(a.wealth for a in m.agents), 2),
                "Total Baseline Wealth": lambda m: round(sum(a.wealth for a in m.agents if isinstance(a, BaselineTrader)), 2),
                "Total Adaptive Wealth": lambda m: round(sum(a.wealth for a in m.agents if isinstance(a, AdaptiveTrader)), 2),
                "Average Wealth": lambda m: round(sum(a.wealth for a in m.agents) /
                                                  max(1, len(m.agents)), 2),
                "Average Baseline Wealth": lambda m: round(sum(a.wealth for a in m.agents if isinstance(a, BaselineTrader)) /
                                                           max(1, len([a for a in m.agents if isinstance(a, BaselineTrader)])), 2),
                "Average Adaptive Wealth": lambda m: round(sum(a.wealth for a in m.agents if isinstance(a, AdaptiveTrader)) /
                                                           max(1, len([a for a in m.agents if isinstance(a, AdaptiveTrader)])), 2),
                "Baseline Reliability": lambda m: {
                    source_id: round(
                        sum(a.reliabilities[source_id] for a in m.agents if isinstance(a, BaselineTrader)) / 
                        max(1, len([a for a in m.agents if isinstance(a, BaselineTrader)])), 4
                    )
                    for source_id in m.info_source_config.keys()
                },
                "Adaptive Reliability": lambda m: {
                    source_id: round(
                        sum(a.reliabilities[source_id] for a in m.agents if isinstance(a, AdaptiveTrader)) / 
                        max(1, len([a for a in m.agents if isinstance(a, AdaptiveTrader)])), 4
                    )
                    for source_id in m.info_source_config.keys()
                }
            },
            agent_reporters={
                "Wealth": "wealth",
                "Beliefs": lambda a: {
                    f"Event {eid}": round(b, 4) for eid, b in a.beliefs.items()
                },
            }
        )

        # Create agents with heterogeneous initial wealth
        wealth_mean = 500
        wealth_variance = 200
        wealth_std = math.sqrt(wealth_variance)

        risk_levels = [0.3, 0.6, 0.9]

        # Percentage of adaptive agents
        n_adaptive_agents = int(n_agents * self.adaptive_ratio)
        n_baseline_agents = n_agents - n_adaptive_agents

        agent_types = ["baseline"] * n_baseline_agents + ["adaptive"] * n_adaptive_agents
        self.random.shuffle(agent_types)

        for agent_type in agent_types:
            sampled_wealth = self.random.gauss(wealth_mean, wealth_std)
            sampled_wealth = max(0.01, sampled_wealth)

            risk_level = self.random.choice(risk_levels)

            if agent_type == "baseline":
                BaselineTrader(
                    model=self,
                    wealth=sampled_wealth,
                    risk=risk_level
                )

            elif agent_type == "adaptive":
                weight_factor_update = 0.1  # The lower this is, the more weight the agent gives to recent performance when updating its weight factors

                AdaptiveTrader(
                    model=self,
                    wealth=sampled_wealth,
                    risk=risk_level,
                    weight_factor_update_rate=weight_factor_update
                )


    @property
    def is_start_of_day(self):
        return self.current_tick % self.ticks_per_day == 0

    @property
    def is_end_of_day(self):
        return (self.current_tick + 1) % self.ticks_per_day == 0

    @property
    def is_during_day(self):
        return not self.is_start_of_day and not self.is_end_of_day
    
    @property
    def today(self):
        return self.current_tick // self.ticks_per_day

    def generate_events(self):
        if self.events_gen_count < self.n_events:
            if self.random.random() < self.event_gen_prob:
                event_id = self.events_gen_count
                min_duration, max_duration = self.event_duration_range
                duration = self.random.randint(min_duration, max_duration)

                new_event = {
                    "outcome": self.random.choice([0,1]),
                    "end_day": self.today + duration,
                    "market_price": 0.5
                }
                self.active_events[event_id] = new_event

                self.buy_orders[event_id] = []
                self.sell_orders[event_id] = []
                self.events_gen_count += 1

                if self.debug:
                    print(f"\t[NEW EVENT] (id: {event_id} | duration: {new_event['end_day'] - self.today} | outcome: {new_event['outcome']})")
                    print(f"\tActive Events: {len(self.active_events)}\n")
                    print(f"\tInitial Beliefs for event {event_id}:")

                self.agents.do("start_new_event", event_id=event_id)

    def aggregate_market_prices(self):
        for event_id, event_data in self.active_events.items():
            all_beliefs = [
                agent.beliefs[event_id] 
                for agent in self.agents 
                if event_id in agent.beliefs
            ]

            event_data["market_price"] = 0.5 * (min(all_beliefs) + max(all_beliefs))

            if self.debug:
                print(f"\t[NEW MARKET PRICE FOR EVENT {event_id}] {event_data["market_price"]:.4f}")
                print(f"\tBeliefs after Market Price change for event {event_id}:")

    def end_events(self):
        events_ending = [(event_id, event_data) for event_id, event_data in self.active_events.items() if self.today >= event_data["end_day"]]

        for event_id, event_data in events_ending:
            if self.debug:
                print(f"\t[END OF EVENT {event_id}] Outcome: {event_data["outcome"]}")

            self.finished_events[event_id] = self.active_events[event_id]
            del self.active_events[event_id]

            self.agents.do("end_event", event_id, event_data["outcome"])

    def all_events_ended(self):
        return (
            self.events_gen_count >= self.n_events 
            and len(self.active_events) == 0
        )
        
    def generate_information_signal(self):
        self.daily_news = {}

        for event_id, event_data in self.active_events.items():
            self.daily_news[event_id] = {}
            truth = event_data["outcome"]

            for info_source_id, info_source_data in self.info_source_config.items():
                k = np.random.poisson(info_source_data["arrival_rate"])

                if k == 0:
                    continue

                daily_impacts = []

                for _ in range(k):
                    correct_signal = self.random.random() < info_source_data["precision"]

                    if truth == 1:
                        direction = 1 if correct_signal else -1
                    else:
                        direction = -1 if correct_signal else 1

                    base_impact = 0.5 * direction

                    variance_diff = self.random.gauss(
                        0,
                        info_source_data["impact_variance"]
                    )

                    variance_diff = abs(variance_diff)
                    variance_diff = max(0, min(0.5, variance_diff))

                    if direction == 1:
                        impact = base_impact - variance_diff
                    else:
                        impact = base_impact + variance_diff

                    impact = max(-0.5, min(0.5, impact))
                
                    daily_impacts.append(impact)
                
                self.daily_news[event_id][info_source_id] = sum(daily_impacts) / len(daily_impacts)

                if self.debug:
                    print(f"\t[NEWS GENERATED FOR EVENT {event_id}] (Info Source: {info_source_id} | {k} news | Overall Impact : {self.daily_news[event_id][info_source_id]:.4f})")

            if self.debug:
                print(f"\tBeliefs after Receiving News for event {event_id}:")
    
    def process_orders(self):
        self.daily_prices.append({})

        for event_id in self.active_events.keys():
            executed_agents = set()
            
            buys = self.buy_orders[event_id]
            sells = self.sell_orders[event_id]

            # Sort Order Book
            buys.sort(key=lambda x: x["price"], reverse=True)
            sells.sort(key=lambda x: x["price"], reverse=False)

            last_buy_price = None
            last_sell_price = None
            
            executable_buys = []
            executable_sells = []
            
            b_idx, s_idx = 0, 0
            
            # Match Volume
            while b_idx < len(buys) and s_idx < len(sells):
                buyer = buys[b_idx]
                seller = sells[s_idx]
                
                if buyer["price"] >= seller["price"]:
                    sell_qty = abs(seller["quantity"]) # Sell quantity is negative
                    buy_qty = buyer["quantity"]
                    
                    match_volume = min(buy_qty, sell_qty)
                    
                    last_buy_price = buyer["price"]
                    last_sell_price = seller["price"]
                    
                    executable_buys.append({"agent": buyer["agent"], "qty": match_volume})
                    executable_sells.append({"agent": seller["agent"], "qty": match_volume})
                    
                    buyer["quantity"] -= match_volume
                    seller["quantity"] += match_volume
                    
                    # Move to the next person in line if their order is fully filled
                    if buyer["quantity"] == 0:
                        b_idx += 1
                    if seller["quantity"] == 0:
                        s_idx += 1
                else:
                    break # The highest buyer won't meet the lowest seller. Stop matching
                    
            # Calculate Clearing Price and Execute Orders
            if last_buy_price is not None and last_sell_price is not None:
                # Clearing Price = middle of the last successful match
                clearing_price = round((last_buy_price + last_sell_price) / 2.0, 2)
                
                if self.debug:
                    print(f"\n\tEvent {event_id} Cleared! Clearing Price: {clearing_price:.2f}")
                    
                # Execute all matched orders at the same Clearing Price
                for b in executable_buys:
                    b["agent"].execute_order(event_id, {"quantity": b["qty"], "price": clearing_price})
                    executed_agents.add(b["agent"])
                    
                for s in executable_sells:
                    s["agent"].execute_order(event_id, {"quantity": -s["qty"], "price": clearing_price})
                    executed_agents.add(s["agent"])
                    
                # Update the true market price for the next day
                self.active_events[event_id]["market_price"] = clearing_price
                self.daily_prices[self.today][event_id] = { "sell_price": clearing_price, "buy_price": clearing_price }
            else:
                if self.debug:
                    print(f"\n\tEvent {event_id} - No matches")
                self.daily_prices[self.today][event_id] = { "sell_price": None, "buy_price": None }

            self.buy_orders[event_id] = []
            self.sell_orders[event_id] = []

            for agent in self.agents:
                was_successful = agent in executed_agents
                agent.update_weight_factor(was_successful, event_id)
                
        self.agents.do("baseline_update_reliabilities")


    def step(self):
        if self.is_start_of_day:
            self.generate_events()
            self.generate_information_signal()

        if self.is_during_day:
            self.aggregate_market_prices()

        self.agents.do("step")

        if self.is_end_of_day:
            self.process_orders()
            self.end_events()

        # Collect data for visualization
        self.datacollector.collect(self)

        self.current_tick += 1

        if self.all_events_ended():
            self.running = False