import solara
from mesa.visualization.utils import update_counter
from market import PredictionMarketModel
from matplotlib.figure import Figure
import matplotlib as plt
import pandas as pd


INFO_SOURCES = {
    "Good": {"arrival_rate": 3, "precision": 0.9, "impact_variance": 0.1},
    "Bad": {"arrival_rate": 7, "precision": 0.3, "impact_variance": 0.5}
}

model_params = {
    "n_agents": {
        "type": "SliderInt",
        "value": 8,
        "label": "Number of Agents",
        "min": 2,
        "max": 100,
        "step": 1
    },
    "adaptive_ratio": {
        "type": "SliderFloat",
        "value": 0.5,
        "label": "Adaptive Agents Ratio",
        "min": 0,
        "max": 1,
        "step": 0.1
    },
    "n_events": {
        "type": "SliderInt",
        "value": 20,
        "label": "Number of Events",
        "min": 1,
        "max": 500,
        "step": 1
    },
    "event_gen_prob": {
        "type": "SliderFloat",
        "value": 1,
        "label": "Event Generation Probability",
        "min": 0,
        "max": 1,
        "step": 0.1
    },
    "ticks_per_day": {
        "type": "SliderInt",
        "value": 5,
        "label": "Ticks per Day",
        "min": 3,
        "max": 20,
        "step": 1
    },
    "event_duration_range": (5,15),
    "info_source_config": INFO_SOURCES,
    "seed": 1
}

market_model = PredictionMarketModel(
    event_duration_range=(5,15),
    info_source_config=INFO_SOURCES,
    seed=1
)

@solara.component
def StatsBar(model):
    update_counter.get()
    
    try:
        df = model.datacollector.get_agent_vars_dataframe()
    except ValueError:
        df = pd.DataFrame()

    if not df.empty and "Wealth" in df.columns:
        flat = df.reset_index()
        agent_col = flat.columns[1]
        initial_wealth = flat.groupby(agent_col)["Wealth"].first()
        current_wealth = flat.groupby(agent_col)["Wealth"].last()
    else:
        initial_wealth = {}
        current_wealth = {}

    baseline_gain = 0.0
    adaptive_gain = 0.0
    n_baseline = 0
    n_adaptive = 0

    for agent in model.agents:
        aid = agent.unique_id
        gain = current_wealth.get(aid, agent.wealth) - initial_wealth.get(aid, agent.wealth)
        if type(agent).__name__ == "AdaptiveTrader":
            n_adaptive += 1
            adaptive_gain += gain
        else:
            n_baseline += 1
            baseline_gain += gain

    stats = {
        "Day":                  model.today,
        "Tick":                 model.current_tick,
        "Active Events":        len(model.active_events),
        "Baseline Agents":      n_baseline,
        "Adaptive Agents":      n_adaptive,
        "Baseline Wealth Gain": f"{baseline_gain:+.2f}",
        "Adaptive Wealth Gain": f"{adaptive_gain:+.2f}",
    }

    with solara.Row():
        for label, value in {"Day": model.today, "Tick": model.current_tick, "Active Events": len(model.active_events)}.items():
            with solara.Card(label, style={"flex": "1", "textAlign": "center"}):
                solara.Markdown(f"## **{value}**")

        with solara.Card("Agents", style={"flex": "1", "textAlign": "center"}):
            solara.Markdown(f"## **{n_baseline} / {n_adaptive}**")
            solara.Text("Baseline / Adaptive", style={"fontSize": "11px", "color": "#888"})

        with solara.Card("Wealth Gain", style={"flex": "1", "textAlign": "center"}):
            solara.Markdown(f"## **{baseline_gain:+.1f} / {adaptive_gain:+.1f}**")
            solara.Text("Baseline / Adaptive", style={"fontSize": "11px", "color": "#888"})

@solara.component
def MarketPricePlot(model, event_id):
    update_counter.get()
    
    if event_id is None:
        return
        
    try:
        df = model.datacollector.get_model_vars_dataframe()
    except ValueError:
        df = pd.DataFrame()
    
    if df.empty or "Market Prices" not in df.columns or "Average Beliefs" not in df.columns:
        solara.Markdown("Waiting for data...")
        return
    
    prices = df["Market Prices"].apply(lambda x: x.get(f"Event {event_id}") if isinstance(x, dict) else None)
    beliefs = df["Average Beliefs"].apply(lambda x: x.get(f"Event {event_id}") if isinstance(x, dict) else None)
    ticks = df["Tick"]

    valid_idx = prices.notna() & beliefs.notna()
    valid_ticks = ticks[valid_idx]
    valid_prices = prices[valid_idx]
    valid_beliefs = beliefs[valid_idx]

    fig = Figure(figsize=(8, 6))
    ax = fig.subplots()
    
    ax.plot(valid_ticks, valid_prices, label="Market Price", color="#1f77b4", linewidth=2)
    ax.plot(valid_ticks, valid_beliefs, label="Avg Belief", color="#ff7f0e", linestyle="--", linewidth=2)
    
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Probability")
    ax.set_xlabel("Ticks")
    ax.xaxis.set_major_locator(plt.ticker.MaxNLocator(integer=True))
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    
    solara.FigureMatplotlib(fig)


@solara.component
def EventData(model):
    update_counter.get()

    active_event_ids = list(model.active_events.keys())
    event_options = [f"Event {eid}" for eid in active_event_ids]

    selected_event = solara.use_reactive(event_options[0] if event_options else None)

    if selected_event.value not in event_options:
        selected_event.value = event_options[0] if event_options else None
    
    event_id = None if not selected_event.value else int(selected_event.value.split(" ")[1])

    with solara.Card("Active Event"):
        with solara.Column(style={"maxWidth": "200px"}):
            solara.Select(label="Select Event", values=event_options, value=selected_event)

        if not event_options:
            solara.Markdown("No Active Events")
            return

        with solara.Column():
            MarketPricePlot(model, event_id)

            solara.Markdown("---")

            with solara.Row(style={"alignItems": "stretch", "gap": "0"}):
                with solara.Column(style={"flex": "1", "alignItems": "center"}):
                    if event_id is not None:
                        solara.Markdown("#### **Event Data**")
                        event_data = model.active_events[event_id]

                        days_left = event_data["end_day"] - model.today

                        solara.Markdown(f"**Outcome:** {event_data['outcome']}")
                        solara.Markdown(f"**Market Price:** {event_data['market_price']:.4f}")
                        solara.Markdown(f"**Days Left:** {days_left}")
                
                solara.HTML(tag="div", unsafe_innerHTML="", style="width:1px; background:#808080;")

                with solara.Column(style={"flex": "1", "alignItems": "center"}):
                    if event_id is not None:
                        solara.Markdown("#### **Today's News Impact**")
                        event_news = model.daily_news.get(event_id, {})
                        if not event_news:
                            solara.Markdown("No news generated today.")
                        else:
                            for source_name, impact in event_news.items():
                                solara.Markdown(f"**{source_name}:** {impact:.4f}")

@solara.component
def AvgWealthPlot(model):
    update_counter.get()

    try:
        df = model.datacollector.get_model_vars_dataframe()
    except ValueError:
        df = pd.DataFrame()
    
    if df.empty or "Average Baseline Wealth" not in df.columns:
        solara.Markdown("Waiting for data...")
        return

    ticks = df["Tick"]

    fig = Figure(figsize=(8, 6))
    ax = fig.subplots()

    ax.plot(ticks, df["Average Baseline Wealth"], label="Baseline", color="#1f77b4", linewidth=2)
    ax.plot(ticks, df["Average Adaptive Wealth"], label="Adaptive", color="#ff7f0e", linewidth=2)

    ax.set_ylabel("Wealth")
    ax.set_xlabel("Ticks")
    ax.xaxis.set_major_locator(plt.ticker.MaxNLocator(integer=True))
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()

    solara.FigureMatplotlib(fig)

@solara.component
def AgentsWealth(model):
    update_counter.get()

    try:
        df = model.datacollector.get_agent_vars_dataframe()
    except ValueError:
        df = pd.DataFrame()

    if not df.empty and "Wealth" in df.columns:
        flat = df.reset_index()
        agent_col = flat.columns[1]
        initial_wealth = flat.groupby(agent_col)["Wealth"].first()
        current_wealth = flat.groupby(agent_col)["Wealth"].last()
    else:
        initial_wealth = {}
        current_wealth = {}

    agent_data = []
    for agent in model.agents:
        agent_type = "Adaptive" if type(agent).__name__ == "AdaptiveTrader" else "Baseline"
        aid = agent.unique_id
        initial = initial_wealth.get(aid, agent.wealth)
        current = current_wealth.get(aid, agent.wealth)
        gain = current - initial
        
        agent_data.append({
            "id": agent.unique_id,
            "type": agent_type,
            "wealth": agent.wealth,
            "gain": gain
        })
    
    agent_data.sort(key=lambda x: x["gain"], reverse=True)
    top_agents = agent_data[:10]

    table_md = "| Rank | Agent ID | Type | Wealth | Gain |\n"
    table_md += "| :--- | :--- | :--- | :--- | :--- |\n"
    for i, a in enumerate(top_agents):
        gain_str = f"+{a['gain']:.2f}" if a["gain"] >= 0 else f"{a['gain']:.2f}"
        table_md += f"| **{i+1}** | {a['id']} | {a['type']} | `{a['wealth']:.2f}` | `{gain_str}` |\n"

    with solara.Card("Agent Wealth"):
        with solara.Column(style={"flex": "1", "alignItems": "center"}):
            solara.HTML(tag="div", unsafe_innerHTML="", style="height: 55px;")
            AvgWealthPlot(model)
            solara.Markdown("---")
            solara.Markdown("#### **Leaderboard**")
            solara.Markdown(table_md)

@solara.component
def InformationSourcesData(model):
    update_counter.get()

    try:
        df = model.datacollector.get_model_vars_dataframe()
    except ValueError:
        df = pd.DataFrame()

    base_rel = df["Baseline Reliability"].iloc[-1] if not df.empty and "Baseline Reliability" in df.columns else {}
    adapt_rel = df["Adaptive Reliability"].iloc[-1] if not df.empty and "Adaptive Reliability" in df.columns else {}

    with solara.Card("Information Sources"):
        with solara.Row(style={"flexWrap": "wrap"}):
            for source_name, config in INFO_SOURCES.items():
                with solara.Card(source_name):
                    solara.Markdown(f"**Arrival Rate:** {config['arrival_rate']}")
                    solara.Markdown(f"**Impact Variance:** {config['impact_variance']}")
                    solara.Markdown(f"**Precision:** {config['precision']}")
                    
                    solara.Markdown("---")

                    b_val = base_rel.get(source_name, 0.0)
                    a_val = adapt_rel.get(source_name, 0.0)
                    
                    solara.Markdown(f"**Baseline's Reliability:** `{b_val:.2f}`")
                    solara.Markdown(f"**Adaptive's Reliability:** `{a_val:.2f}`")


@solara.component
def Dashboard(model):
    with solara.Column():
        StatsBar(model)
        with solara.Columns([1,1]):
            with solara.Column():
                EventData(model)
            with solara.Column():
                AgentsWealth(model)
        InformationSourcesData(model)


@solara.component
def Page():
    from mesa.visualization.solara_viz import ModelController, ModelCreator, ShowSteps

    reactive_model = solara.use_reactive(market_model)
    reactive_model_params = solara.use_reactive({})
    reactive_play_interval = solara.use_reactive(100)
    reactive_render_interval = solara.use_reactive(1)
    reactive_use_threads = solara.use_reactive(False)

    with solara.AppBar():
        solara.AppBarTitle("Prediction Market Multi-Agent System")
        solara.lab.ThemeToggle()

    with solara.Sidebar():
        with solara.Card("Controls"):
            solara.SliderInt(
                label="Play Interval (ms)",
                value=reactive_play_interval,
                on_value=reactive_play_interval.set,
                min=1,
                max=500,
                step=10,
            )
            solara.SliderInt(
                label="Render Interval (steps)",
                value=reactive_render_interval,
                on_value=reactive_render_interval.set,
                min=1,
                max=100,
                step=2,
            )
            if reactive_use_threads.value:
                solara.Text("Increase play interval to avoid skipping plots")

            def set_reactive_use_threads(value):
                reactive_use_threads.set(value)

            solara.Checkbox(
                label="Use Threads",
                value=reactive_use_threads,
                on_value=set_reactive_use_threads,
            )
            ModelController(
                reactive_model,
                model_parameters=reactive_model_params,
                play_interval=reactive_play_interval,
                render_interval=reactive_render_interval,
                use_threads=reactive_use_threads,
            )
        with solara.Card("Model Parameters"):
            ModelCreator(reactive_model, model_params, model_parameters=reactive_model_params)
        with solara.Card("Information"):
            ShowSteps(reactive_model.value)

    Dashboard(reactive_model.value)