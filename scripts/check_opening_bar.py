"""Read-only source audit. Outputs counts only. Never imported by V2."""

import pandas as pd
from dv2_raw import ROOT, conn, V1
from dragon_data import DATA
from pathlib import Path


def check():
    out = []

    def compare(tag, a, b, tolerance):
        z = c.execute(
            f"""select count(*) n, countif(a.open=b.open) same_open,countif(a.close=b.open) close_at_open,
    countif(abs(a.vol-b.vol)<={tolerance}) same_vol,countif(abs(a.amount-b.amount)<=1) same_amount,
    countif(a.high>a.low) range_bar,countif(a.vol>b.vol+{tolerance}) higher_vol,
    countif(b.high>b.low) ref_range, countif(a.open=b.open and a.close=b.close and a.vol=b.vol and abs(a.amount-b.amount)<0.01) identical
    from ({a}) a join ({b}) b using(dt,ts_code) where b.vol>0 and b.amount>0 and b.open>0"""
        ).df()
        out.append(z.assign(source=tag))

    with conn() as c:
        for day in ["20261230", "20261231"]:
            path = (
                Path("D:/vibecoding_project/p1/dragon_hunter_pc/data/auction/snapshots")
                / day
                / "092506.parquet"
            )
            compare(
                day,
                f"""select *, '{day}' dt from '{DATA}/parquet/stk_mins/202612/part_member_{day}.parquet' where substr(trade_time,12,5)='09:30'""",
                f"""select ts_code,'{day}' dt,open,price as close,open as high,open as low,volume*100 vol,amount_yuan amount from '{path.as_posix()}' where quote_time between '{day}092500' and '{day}092506'""",
                99,
            )
        compare(
            "train_reference",
            f"""select * from '{ROOT.as_posix()}/dev/first*.parquet' where dt between '20221010' and '20250630'""",
            f"""select *,trade_date dt from '{DATA}/clean/stk_auction_o.parquet' where trade_date between '20221010' and '20250630'""",
            0,
        )
    df = pd.concat(out)
    print(df.to_string(index=False))
    df.to_csv(ROOT / "bar_check.csv", index=False)


if __name__ == "__main__":
    check()
