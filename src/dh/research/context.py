"""Prior-session cross-market diagnostics, no forward fill through holidays."""

import pandas as pd
from dh.data.duck import src, connect

INDICES = ["sw_daily", "ci_daily", "dc_daily", "ths_daily", "tdx_daily"]
SIGNALS = {
    "margin": "sum(rzmre-rzche) financing_delta",
    "hsgt_top10": "sum(net_amount) connect_top10_net",
    "etf_share_size": "sum(total_size) etf_total_size",
    "limit_step": "max(try_cast(nums as integer)) max_streak",
    "limit_cpt_list": "arg_max(name,up_nums) leading_theme,max(up_nums) theme_boards",
    "moneyflow_mkt_dc": "avg(net_amount_rate) market_flow_rate",
    "vix_index": "avg(try_cast(close as double)) vix",
    "fx_daily": "avg(bid_close) filter(ts_code='USDCNH.FXCM') usdcnh",
    "fut_daily": "avg(close/nullif(pre_close,0)-1) filter(ts_code='IF.CFX') if_return",
    "index_global": "avg(pct_chg/100) filter(ts_code='HSI') hsi_return,avg(pct_chg/100) filter(ts_code='SPX') spx_return",
    "stk_auction_o": "sum(amount) auction_open_amount",
    "stk_auction_c": "sum(amount) auction_close_amount",
}
for name in INDICES:
    SIGNALS[name] = f"avg((pct_change>0)::int) {name}_breadth"


def context(keys):
    x = keys[["dt", "prev"]].drop_duplicates().copy()
    if not x.prev.lt(x.dt).all() or x.dt.duplicated().any():
        raise ValueError("Invalid prior calendar")
    with connect(4) as c:
        for name, expr in SIGNALS.items():
            df = c.execute(
                f"""select trade_date as prev,{expr} from {src(name)}
                where trade_date between ? and ? group by 1""",
                [x.prev.min(), x.prev.max()],
            ).df()
            x = x.merge(df, on="prev", how="left", validate="m:1")
    cols = [name + "_breadth" for name in INDICES]
    x["breadth_sources"] = x[cols].count(axis=1)
    x["breadth_median"] = x[cols].median(axis=1).where(x.breadth_sources >= 3)
    return x
