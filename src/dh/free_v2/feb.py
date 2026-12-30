from pathlib import Path
import sys
from dh.free_hold.fit import pd, KEY, START, fit_model, score, BREAK


def quarterly(out):
    folder = out / "feb"
    folder.mkdir(exist_ok=True)
    data = out
    x = pd.concat([pd.read_parquet(data / f"b{t}.parquet") for t in [35, 45, 60]])
    x = x.merge(
        pd.read_parquet(data / "targets.parquet"), on=KEY + ["decision"], validate="1:1"
    ).sort_values(["dt", "decision", "ts_code"])
    x = x[x.dt >= "20250206"].reset_index(drop=True)
    x["loss"] = (x.net < -0.02).astype(int)
    x["profit"] = x.net.clip(-0.1, 0.1)
    dates = sorted(x.dt.unique())
    logs = []
    for q, g in x[x.dt >= START].groupby(pd.to_datetime(x.dt).dt.to_period("Q")):
        cut = dates[dates.index(g.dt.min()) - 5]
        train = x[x.known.fillna("99999999") < cut]
        for k in ["fill", "loss", "profit"]:
            tr = train if k == "fill" else train[train.net.notna()]
            assert tr.known.max() < cut
            fit_model(
                folder,
                q,
                k,
                tr,
                BREAK,
                tr["filled" if k == "fill" else k],
                k != "profit",
            )
            x.loc[g.index, "p_" + k] = score(folder, q, k, g)
            logs.append(dict(period=q, head=k, n=len(tr), last=tr.known.max(), cut=cut))
        print(q, len(train), flush=True)
    pd.DataFrame(logs).to_csv(folder / "folds.csv", index=False)
    x[(x.dt >= START) & (x.decision == 60)].to_parquet(
        folder / "ten.parquet", index=False
    )


if __name__ == "__main__":
    quarterly(Path(sys.argv[1]))
