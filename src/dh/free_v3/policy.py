from dh.free_hold.account import plans
from dh.free_hold.fit import KEY
from dh.free_v2.portfolio import veto
from .model import VARIANTS
from itertools import product

SHIELDS = {
    "none": [],
    "sector": ["contagion"],
    "trap": ["trap"],
    "weak": ["weak"],
    "fade": ["fade"],
    "combined": ["contagion", "trap", "fade"],
}
CONTROL = ("off", False, True, "none")


def grid():
    for cfg in product(
        ["original", *VARIANTS, "off"], [False, True], [False, True], SHIELDS
    ):
        if cfg[0] == "off" and cfg[1]:
            continue
        yield cfg


def decide(cfg, a, best, b, flags, events, cal, ctx):
    mode, tight, split, shield = cfg
    if mode == "off":
        a = a.iloc[:0]
    elif tight:
        a = a[(a.p_prior > 0.002) & (a.p_premium > 0.002)]
    p = plans(
        a, best, b, flags, gain=0.08 if tight else 0.07, industry=True, original=split
    )
    p = veto(p, events, cal)
    if not SHIELDS[shield]:
        return p
    checks = p.merge(ctx[KEY + SHIELDS[shield]], on=KEY, how="left", validate="1:1")
    return checks.loc[~checks[SHIELDS[shield]].fillna(True).any(axis=1), p.columns]
