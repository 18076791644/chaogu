from pathlib import Path
import shutil, sys
from dh.free_hold import features, fit
from dh.free_hold.source import db as connect
from dh.free_hold.fit import (
    pd,
    attach,
    labels,
    mood,
    fields,
    START,
    fit_model,
    score,
    KEY,
)


def prepare(b, out):
    out.mkdir(parents=True, exist_ok=False)
    for k in ("bars", "snap", "cal", "execution66"):
        shutil.copyfile(b / f"{k}.parquet", out / f"{k}.parquet")
    shutil.copyfile(b / "index.parquet", out / "index.parquet")
    with connect() as c:
        c.read_parquet(str(b / "raw.parquet")).create_view("r")
        c.execute(
            """copy (select r.* exclude(sector),j.l2_name sector from r left join 'E:/tigerboard_data/clean/index_member_all.parquet' j on r.ts_code=j.ts_code and j.in_date<=r.dt and (j.out_date is null or j.out_date>r.dt)
qualify row_number() over(partition by r.ts_code,r.dt order by j.in_date desc,j.l2_code)=1 order by r.dt,r.ts_code) to ? (format parquet)""",
            [str(out / "raw.parquet")],
        )
    features.prepare_panels(out)


def monthly(out, pool):
    folder = out / ("em" if pool is not None else "qq")
    folder.mkdir(exist_ok=True)
    a, x = attach(pd.read_parquet(out / "boards.parquet"), pool)
    mood_frame = mood(out, pool is not None)
    mood_frame.to_parquet(folder / "mood.parquet", index=False)
    x = x.merge(mood_frame.rename(columns={"dt": "prev"}), on="prev", validate="m:1")
    labels(a, x, out)
    logs = []
    for k, cols in fields(pool is not None).items():
        z = x if k == "exit" else a
        known = {"prior": "known", "seal": "dt", "break": "dt"}.get(k, "nxt")
        for month, g in z[z.dt >= START].groupby(z.dt.str[:6]):
            cut = month + "01"
            tr = z[(z.dt < cut) & (z[known].fillna("99999999") < cut) & z[k].notna()]
            if k != "exit":
                tr = tr[tr.dt >= "20250201"]
            assert len(tr) >= 300 and tr[known].max() < g.dt.min()
            fit_model(folder, month, k, tr, cols, tr[k], k in ("seal", "break"))
            z.loc[g.index, "p_" + k] = score(folder, month, k, g)
            z.loc[g.index, "ref_" + k] = tr[k].mean()
            logs.append(
                dict(
                    period=month,
                    head=k,
                    n=len(tr),
                    last=tr[known].max(),
                    cut=cut,
                    ref=tr[k].mean(),
                )
            )
        print(folder, k, len(z), flush=True)
    pd.DataFrame(logs).to_csv(folder / "folds.csv", index=False)
    a[a.dt >= START].to_parquet(folder / "first.parquet", index=False)
    x.loc[x.dt >= START, KEY + ["p_exit"]].to_parquet(
        folder / "exit.parquet", index=False
    )


if __name__ == "__main__":
    b, out = map(Path, sys.argv[1:3])
    prepare(b, out)
    monthly(out, None)
    fit.quarterly(out)
