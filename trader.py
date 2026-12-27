import mesa
import math

class Trader(mesa.Agent):
    def __init__(self, model, wealth, risk):
        super().__init__(model)
        self.wealth = wealth
        # > risk = cautious; < risk = risk taker
        self.risk = risk

        self.alpha = 2 # defines pessimist vs optimist agents
        self.beta = 2

        # Event data stored as { event_id: value }
        self.beliefs = {}
        self.weight_factor = {}
        self.holdings = {}
        self.q_star = {}
        
        # inst_utilities[d] = isntantaneous utility on day d
        self.inst_utilities = [self.compute_current_risk_utility(),]

        # { info_source_id: value }
        self.reliabilities = {
            info_source_id: max(0.0, min(1.0, self.model.random.gauss(0.5, 0.25)))
            for info_source_id in self.model.info_source_config
        }
        self.availabilities = {
            info_source_id: self.model.random.choice([0, 0.5, 1]) 
            for info_source_id in self.model.info_source_config
        }
    
    def compute_current_risk_utility(self):
        wealth_safe = max(0.00001, self.wealth)
        return wealth_safe**(1 - self.risk) / (1 - self.risk)
       

    def start_new_event(self, event_id):
        self.beliefs[event_id] = self.model.random.betavariate(self.alpha, self.beta)
        self.holdings[event_id] = 0
        self.weight_factor[event_id] = self.model.random.random() 

        self.init_aggregated_events_info(event_id)
        
        if self.model.debug:
            print(f"\t\tAgent {self.unique_id}: {self.beliefs[event_id]:.2f}")

    def end_event(self, event_id, event_outcome):
        h = self.holdings[event_id]

        if event_outcome == 1 and h > 0:
            self.wealth += h
        elif event_outcome == 0 and h < 0:
            self.wealth += abs(h)
        
        if self.model.debug:
            print(f"\t\tAgent {self.unique_id}: final wealth={self.wealth:.2f}")

        self.adaptive_update_reliabilities(event_id, event_outcome)

        del self.beliefs[event_id]
        del self.weight_factor[event_id]
        del self.holdings[event_id]
        del self.q_star[event_id]


    def update_beliefs_from_info(self):
        for info_source_id, availability in self.availabilities.items():

            if availability == 0:
                continue
            if availability == 0.5 and self.model.random.random() >= 0.5:
                continue

            for event_id, event_news in self.model.daily_news.items():
                if info_source_id in event_news:
                    impact = event_news[info_source_id]

                    self.update_aggregated_events_info(info_source_id, event_id, impact)

                    b_old = self.beliefs[event_id]
                    r = self.reliabilities[info_source_id]

                    # UPDATE
                    self.beliefs[event_id] = r * max(0.0, min(1.0, b_old - impact * math.log(b_old + 0.00001))) + (1 - r) * b_old

                    if self.model.debug:
                        print(f"\t\tAgent {self.unique_id}: {self.beliefs[event_id]:.2f}")

    def update_beliefs_from_market(self):
        for event_id, event_data in self.model.active_events.items():
            b_old = self.beliefs[event_id]
            weight_factor = self.weight_factor[event_id]
            market_price = event_data["market_price"]

            # UPDATE
            self.beliefs[event_id] = weight_factor * b_old + (1 - weight_factor) * market_price

            if self.model.debug:
                print(f"\t\tAgent {self.unique_id}: {self.beliefs[event_id]:.2f}")
    
    def compute_utility(self):
        if self.model.today == 0:
            return self.inst_utilities[0]

        risk_utility = self.compute_current_risk_utility()

        self.inst_utilities.append(risk_utility)

        H = min(5, len(self.inst_utilities))
        discount_factors = [math.exp(-0.5 * i) for i in range(H)]
        discount_factors = [w / sum(discount_factors) for w in discount_factors]
        utility = 0
        for h in range(H):
            utility += discount_factors[h] * self.inst_utilities[-1-h]

        return utility

    def compute_q_star(self):
        utility = self.compute_utility()

        if self.model.debug:
            print(f"\t\tUtility: {utility}")

        theta = self.risk

        
        for event_id, event_data in self.model.active_events.items():

            pi = max(0.01, min(0.99, event_data["market_price"]))
            b = max(0.01, min(0.99, self.beliefs[event_id]))

            inv_theta = 1 / theta

            numerator = (
                ((1 - pi) ** inv_theta) * (b ** inv_theta)
                - (pi ** inv_theta) * ((1 - b) ** inv_theta)
            ) * utility

            denominator = (
                (1 - pi) * (pi ** inv_theta) * ((1 - b) ** inv_theta)
                + pi * ((1 - pi) ** inv_theta) * (b ** inv_theta)
            )

            if denominator == 0:
                self.q_star[event_id] = 0
            else:
                self.q_star[event_id] = numerator / denominator
            if self.model.debug:
                print(
                    f"\t\tEvent {event_id} | b={b:.2f} | pi={pi:.2f} | "
                    f"diff={b-pi:.2f} | utility={utility:.2f} | "
                    f"Q*_scaled={self.q_star[event_id]:.2f}"
                )

    def place_orders(self):
        available_wealth = max(0.0, self.wealth)

        event_ids = list(self.model.active_events.keys())
        self.model.random.shuffle(event_ids)

        for event_id in event_ids:
            q_star = self.q_star[event_id]
            q_star_int = int(math.floor(q_star))
            holdings = self.holdings[event_id]

            num_units = q_star_int - holdings

            price = max(0.01, min(0.99, self.beliefs[event_id]))

            if self.model.debug:
                print(f"\t\tCurrent holdings: {holdings:.2f}")
                print(f"\t\tQ*_raw: {self.q_star[event_id]:.2f}")
                print(f"\t\tQ*_int: {q_star_int}")
                print(f"\t\tAvailable wealth: {available_wealth:.2f}")

            # BUY
            if num_units > 0:
                closing_shorts = min(num_units, max(0, -holdings))
                opening_longs = num_units - closing_shorts

                # Check how much this will cost (closing shorts gives us cash, opening longs costs cash)
                net_cost = (opening_longs * price) - (closing_shorts * (1.0 - price))

                if net_cost > available_wealth:
                    # We can't afford it all. Do all closing_shorts, then buy whatever longs we can afford
                    new_avail = available_wealth + (closing_shorts * (1.0 - price))
                    allowed_longs = math.floor(new_avail / price)
                    quantity = closing_shorts + allowed_longs
                else:
                    quantity = num_units

                if quantity > 0:
                    self.model.buy_orders[event_id].append({
                        "agent": self,
                        "quantity": quantity,
                        "price": price
                    })
                    # Deduct cost from available wealth
                    actual_closing = min(quantity, max(0, -holdings))
                    actual_opening = quantity - actual_closing
                    actual_net_cost = (actual_opening * price) - (actual_closing * (1.0 - price))
                    if actual_net_cost > 0:
                        available_wealth -= actual_net_cost
                
                    if self.model.debug:
                        print(
                            f"\t\t[BUY ORDER] qty: {quantity} | price: {price:.2f} | "
                            f"net_cost: {actual_net_cost:.2f} "
                            f"(closing shorts: {actual_closing}, opening longs: {actual_opening})"
                        )

            # SELL
            elif num_units < 0:
                sell_qty = abs(num_units)
                closing_longs = min(sell_qty, max(0, holdings))
                opening_shorts = sell_qty - closing_longs
                
                # Check cost (closing longs gives cash, opening shorts costs upfront collateral)
                net_cost = (opening_shorts * (1.0 - price)) - (closing_longs * price)

                if net_cost > available_wealth:
                    # Can't afford it all. Sell owned longs, then short whatever we can afford
                    new_avail = available_wealth + (closing_longs * price)
                    allowed_shorts = math.floor(new_avail / (1.0 - price))
                    quantity = closing_longs + allowed_shorts
                else:
                    quantity = sell_qty

                if quantity > 0:
                    self.model.sell_orders[event_id].append({
                        "agent": self,
                        "quantity": -quantity,
                        "price": price
                    })
                    # Deduct cost from available wealth
                    actual_closing = min(quantity, max(0, holdings))
                    actual_opening = quantity - actual_closing
                    actual_net_cost = (actual_opening * (1.0 - price)) - (actual_closing * price)
                    if actual_net_cost > 0:
                        available_wealth -= actual_net_cost

                    if self.model.debug:
                        print(
                            f"\t\t[SELL ORDER] qty: {quantity} | price: {price:.2f} | "
                            f"net_cost: {actual_net_cost:.2f} "
                            f"(closing longs: {actual_closing}, opening shorts: {actual_opening})"
                        )

    def execute_order(self, event_id, order):
        qty = order["quantity"]
        price = order["price"]

        if qty > 0:  # BUYING
            # Closing shorts (Unlocks collateral, gives cash back)
            closing_shorts = min(qty, max(0, -self.holdings[event_id]))
            # Opening longs (Normal purchase, costs price)
            opening_longs = qty - closing_shorts
            
            self.wealth += closing_shorts * (1.0 - price)
            self.wealth -= opening_longs * price
            self.holdings[event_id] += qty

        elif qty < 0: # SELLING
            sell_qty = abs(qty)
            # Closing longs (Selling what you own, gives cash back)
            closing_longs = min(sell_qty, max(0, self.holdings[event_id]))
            # Opening shorts (Creating new shares, requires upfront collateral)
            opening_shorts = sell_qty - closing_longs

            self.wealth += closing_longs * price
            self.wealth -= opening_shorts * (1.0 - price)
            self.holdings[event_id] -= sell_qty

        if self.model.debug:
            print(f"\t\tAgent {self.unique_id}: wealth={self.wealth:.2f} | holdings for event {event_id}: {self.holdings[event_id]:.2f}")

    def update_weight_factor(self, was_successful, event_id): 
        if was_successful:
            # Update weight_factor to trust more
            self.weight_factor[event_id] = self.model.random.uniform(0.5, 1)
        else:
            # Update weight_factor trust less
            self.weight_factor[event_id] = self.model.random.uniform(0, 0.5)

    def step(self):
        if self.model.is_start_of_day:
            self.update_beliefs_from_info()

        elif self.model.is_during_day:
            self.update_beliefs_from_market()

        elif self.model.is_end_of_day:
            if self.model.debug:
                print(f"\tAgent {self.unique_id}:")

            self.compute_q_star()
            self.place_orders()

class BaselineTrader(Trader):
    def __init__(self, model, wealth, risk):
        super().__init__(model, wealth, risk)
    
    def init_aggregated_events_info(self, event_id):
        pass

    def update_aggregated_events_info(self, info_source_id, event_id, impact):
        pass

    def baseline_update_reliabilities(self):
        
        for info_source_id in self.reliabilities.keys():
            if self.risk == 0.9:
                self.reliabilities[info_source_id] = self.model.random.uniform(0, 0.5)

            elif self.risk == 0.6:
                self.reliabilities[info_source_id] = max(0.0, min(1.0, self.model.random.gauss(0.5, 0.05)))

            else:
                self.reliabilities[info_source_id] = self.model.random.uniform(0.5, 1)

    def adaptive_update_reliabilities(self, event_id, event_outcome):
        pass

class AdaptiveTrader(Trader):
    def __init__(self, model, wealth, risk, weight_factor_update_rate):
        super().__init__(model, wealth, risk)
        
        # { event_id: {info_source_id: sum; count} }
        self.aggregated_events_info = {}

        if weight_factor_update_rate is None:
            self.weight_factor_update_rate = self.model.random.uniform(0.5, 0.9)
        else:
            self.weight_factor_update_rate = weight_factor_update_rate
            
    def init_aggregated_events_info(self, event_id):
        self.aggregated_events_info[event_id] = {
            info_source_id: {
                "sum": 0,
                "count": 0
            }
            for info_source_id in self.model.info_source_config.keys()
        }

    def update_aggregated_events_info(self, info_source_id, event_id, impact):
        self.aggregated_events_info[event_id][info_source_id]["sum"] += impact
        self.aggregated_events_info[event_id][info_source_id]["count"] += 1
    

    def baseline_update_reliabilities(self):
        pass

    def adaptive_update_reliabilities(self, event_id, event_outcome):
        if self.model.debug:
            print(
                f"\t\t[ADAPTIVE RELIABILITY UPDATE] "
                f"Agent {self.unique_id} ({self.__class__.__name__}) | "
                f"Event {event_id} | outcome={event_outcome}"
            )

        for info_source_id, info in self.aggregated_events_info[event_id].items():
            if info["count"] == 0:
                if self.model.debug:
                    print(
                        f"\t\t\tSource {info_source_id}: no information received, "
                        f"reliability unchanged={self.reliabilities[info_source_id]:.2f}"
                    )
                continue

            old_reliability = self.reliabilities[info_source_id]

            avg_impact = info["sum"] / info["count"]

            adjusted_impact = avg_impact + 0.5
            adjusted_impact = max(0.0, min(1.0, adjusted_impact))

            accuracy_source_event = 1 - abs(adjusted_impact - event_outcome)

            new_reliability = (
                self.weight_factor_update_rate * old_reliability
                + (1 - self.weight_factor_update_rate) * accuracy_source_event
            )

            self.reliabilities[info_source_id] = new_reliability

            if self.model.debug:
                print(
                    f"\t\t\tSource {info_source_id}: "
                    f"count={info['count']} | "
                    f"avg_impact={avg_impact:.2f} | "
                    f"adjusted_impact={adjusted_impact:.2f} | "
                    f"accuracy={accuracy_source_event:.2f} | "
                    f"old_reliability={old_reliability:.2f} -> "
                    f"new_reliability={new_reliability:.2f}"
                )

        del self.aggregated_events_info[event_id]