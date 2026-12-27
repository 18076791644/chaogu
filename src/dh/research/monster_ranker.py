"""Three-Track Low-Position Monster Reranker (LambdaRank + Classifier + Return Ensemble)."""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from dh.data.duck import DERIVED_DIR

OUT = DERIVED_DIR / "monster_ranker"
POOL_PATH = OUT / "monster_pool_29m.parquet"
PRED_PATH = OUT / "tracks_oof_25_26.parquet"

FEATURES = [
    "ths_hot15",
    "dc_hot15",
    "hot_max",
    "lhb_cnt20",
    "log_hm_pos",
    "amt20_rank",
    "nup15",
    "nup40",
    "max_lt20_prev",
    "prev_u_int",
    "prev_lt",
    "prev_ot",
    "gain40",
    "gain35",
    "gap",
    "slope_35_40",
    "pos_in_10m",
    "wick40",
    "log_cash10",
    "cash10_rank",
    "turn_10m",
    "log_max_1m",
    "burst_1m_ratio",
    "accel_5m",
    "sec_gain40",
    "rel_gain40",
    "prev_pct",
    "chg5",
    "chg20",
    "turnover_rate_f",
    "volume_ratio",
    "log_mv",
    "pb",
    "winner_rate",
    "chip_width",
    "dc_rate",
    "ths_d5",
    "auc_lift",
    "auc_surge_last",
    "auc_cancel_drop",
    "auc_imb_925",
    "auc_vol_growth",
]


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly <= 09:40 recognition, popularity, L2, and 10-min ignition features."""
    df = raw[~raw["sealed40"].fillna(True) & ~raw["name"].fillna("").str.contains("ST")].copy()
    df["accel_5m"] = df["cash_36_40"] / (df["cash5"] + 1e5)
    df["burst_1m_ratio"] = df["max_1m_amt"] / (df["avg_amt20"] * 1000.0 / 240.0 + 1e4)
    df["log_max_1m"] = np.log1p(df["max_1m_amt"].clip(lower=0))
    df["log_cash10"] = np.log1p(df["cash10"].clip(lower=0))
    df["turn_10m"] = df["cash10"] / (df["circ_mv"].clip(lower=1) * 10000.0)
    df["slope_35_40"] = df["gain40"] - df["gain35"]
    df["pos_in_10m"] = (df["px40"] - df["lo40"]) / (df["hi40"] - df["lo40"] + 0.01)
    df["wick40"] = (df["hi40"] - df["px40"]) / df["pre_close"].clip(lower=0.01)
    df["log_mv"] = np.log1p(df["circ_mv"].clip(lower=0))
    df["prev_u_int"] = df["prev_u"].fillna(False).astype(float)
    df["hot_max"] = np.maximum(df["ths_hot15"].fillna(0.0), df["dc_hot15"].fillna(0.0))
    df["log_hm_pos"] = np.log1p(df["hm_net20"].clip(lower=0))
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def track_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Return boolean masks for the 3 non-competing low-position monster launch tracks."""
    return {
        "T1_Relay_1to2": (df["prev_u_int"] == 1) & (df["prev_lt"] == 1) & (df["chg20"] <= 0.35),
        "T2_Washout_NRev": (
            (df["prev_u_int"] == 0)
            & df["nup15"].between(1, 2)
            & (df["max_lt20_prev"] <= 2)
            & (df["prev_pct"] < 0)
            & (df["chg20"] <= 0.45)
        ),
        "T3_Hot_Core": (
            (df["hot_max"] > 0)
            & (df["amt20_rank"] >= 0.90)
            & (df["max_lt20_prev"] <= 2)
            & (df["chg20"] <= 0.45)
            & (df["nup15"] >= 1)
        ),
    }


def train_and_evaluate(*, wide=False) -> pd.DataFrame:
    """Run strict quarterly purged walk-forward LambdaRank + Classifier + Regressor per track."""
    warnings.filterwarnings("ignore")
    output = OUT / "wide" if wide else OUT
    output.mkdir(parents=True, exist_ok=True)
    df = engineer_features(pd.read_parquet(POOL_PATH))
    masks = {"T4_Wide": df.dt.notna()} if wide else track_masks(df)

    all_preds = []
    summary_rows = []

    for track_name, mask in masks.items():
        sub = df[mask].sort_values(["dt", "ts_code"]).copy()
        rel = np.zeros(len(sub), dtype=int)
        rel[sub["lim_today"].fillna(False).to_numpy()] = 1
        rel[(sub["lim_today"].fillna(False) & (sub["ret3_41"] >= 0.05)).to_numpy()] = 2
        rel[sub["is_true_monster_entry"].to_numpy()] = 3
        sub["rel_grade"] = rel
        sub["q"] = pd.to_datetime(sub["dt"]).dt.to_period("Q").astype(str)

        oof_r = pd.Series(np.nan, index=sub.index)
        oof_m = pd.Series(np.nan, index=sub.index)
        oof_e = pd.Series(np.nan, index=sub.index)

        for _, g in sub[sub["dt"] >= "20250101"].groupby("q"):
            start = g["dt"].min()
            tr = sub[(sub["dt15"].fillna("99999999") < start) & sub["ret3_41"].notna() & sub["buyable41"]]
            if len(tr) < 150:
                continue
            grp = tr.groupby("dt", sort=False).size().to_numpy()
            rk = lgb.LGBMRanker(
                objective="lambdarank",
                metric="ndcg",
                ndcg_eval_at=[1, 3],
                label_gain=[0, 1, 3, 12],
                n_estimators=80,
                learning_rate=0.05,
                num_leaves=10,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                random_state=42,
                n_jobs=5,
                verbosity=-1,
            )
            rk.fit(tr[FEATURES], tr["rel_grade"], group=grp)
            oof_r.loc[g.index] = rk.predict(g[FEATURES])

            clf = lgb.LGBMClassifier(
                n_estimators=80,
                learning_rate=0.05,
                num_leaves=10,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                random_state=42,
                n_jobs=5,
                verbosity=-1,
            )
            clf.fit(tr[FEATURES], tr["is_true_monster_entry"].astype(int))
            oof_m.loc[g.index] = clf.predict_proba(g[FEATURES])[:, 1]

            rg = lgb.LGBMRegressor(
                n_estimators=80,
                learning_rate=0.05,
                num_leaves=10,
                min_child_samples=25,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=10.0,
                random_state=42,
                n_jobs=5,
                verbosity=-1,
            )
            rg.fit(tr[FEATURES], tr["ret3_41"].clip(-0.15, 0.25))
            oof_e.loc[g.index] = rg.predict(g[FEATURES])

        sub["p_mon"] = oof_m
        sub["e_ret"] = oof_e
        sub["score"] = (
            0.40 * oof_r.groupby(sub["dt"]).rank(pct=True)
            + 0.40 * oof_m.groupby(sub["dt"]).rank(pct=True)
            + 0.20 * oof_e.groupby(sub["dt"]).rank(pct=True)
        )
        ev = sub[sub["score"].notna()].copy()
        ev["track"] = track_name
        ev["rk"] = ev.groupby("dt")["score"].rank(ascending=False, method="first").astype(int)
        all_preds.append(
            ev[
                [
                    "dt",
                    "track",
                    "rk",
                    "ts_code",
                    "name",
                    "pre_close",
                    "px40",
                    "gain40",
                    "cash10",
                    "max_1m_amt",
                    "hot_max",
                    "amt20_rank",
                    "nup15",
                    "p_mon",
                    "e_ret",
                    "score",
                    "buyable41",
                    "dt15",
                    "lim_today",
                    "is_true_monster_entry",
                    "ret3_41",
                    "ret5_41",
                ]
            ]
        )

        ev_eval = ev[ev["dt15"].notna() & (ev["dt"] <= "20261204")].copy()
        m_ev = ev_eval[ev_eval["is_true_monster_entry"]].sort_values(["ts_code", "dt"]).copy()
        m_ev["dt_dt"] = pd.to_datetime(m_ev["dt"])
        m_ev["cid"] = (
            (m_ev["ts_code"] != m_ev["ts_code"].shift(1))
            | ((m_ev["dt_dt"] - m_ev["dt_dt"].shift(1)).dt.days > 20)
        ).cumsum()
        cmap = dict(zip(zip(m_ev["ts_code"], m_ev["dt"]), m_ev["cid"]))
        ev_eval["cid"] = [cmap.get((r.ts_code, r.dt), np.nan) for r in ev_eval.itertuples()]
        tot_c = int(m_ev["cid"].nunique())
        c1 = int(ev_eval.loc[ev_eval["rk"] <= 1, "cid"].dropna().nunique())
        c3 = int(ev_eval.loc[ev_eval["rk"] <= 3, "cid"].dropna().nunique())
        c5 = int(ev_eval.loc[ev_eval["rk"] <= 5, "cid"].dropna().nunique())
        auc = float(roc_auc_score(ev_eval["is_true_monster_entry"].astype(int), ev_eval["score"]))
        summary_rows.append(
            dict(
                track=track_name,
                avg_cand=len(ev_eval) / ev_eval["dt"].nunique(),
                auc=auc,
                campaigns=tot_c,
                top1_hit=c1 / max(1, tot_c),
                top3_hit=c3 / max(1, tot_c),
                top5_hit=c5 / max(1, tot_c),
            )
        )

    preds = pd.concat(all_preds, ignore_index=True)
    preds.to_parquet(output / PRED_PATH.name, index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / "summary.csv", index=False)
    return summary


if __name__ == "__main__":
    s = train_and_evaluate()
    print(s.to_string(index=False))
