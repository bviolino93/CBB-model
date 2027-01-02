"""
Different ways to use the KenPom data to predict margins and totals
more accurately (not price angles). Each is scored on seasons it never
saw (2023+, refitted each season on earlier seasons only) against
KenPom as published and the closing line.

  A  team-points model   one row per team per game: that team's points
                         from its offence vs the other side's defence
                         (KenPom efficiencies, tempos, season-to-date
                         four factors, 3-point luck both ways, missing
                         regulars, rest). Twice the rows of a game
                         model, and the margin and total come out of
                         the same two scores, so they agree.
  B  trajectory          how far KenPom's rating has moved in the last
                         5 games and since the preseason, and how each
                         team has played vs KenPom's own expectation
                         (season-to-date and recent, opponent-adjusted
                         by construction): does KenPom update too slowly?
  C  blend               A and the game-level residual model averaged.
                         Models built differently miss differently.

Every input is known before tip. Also reported: side % in the games
each model likes most (top 10% / 20% by distance from the line).

    python tools/kenpom_alt_accuracy.py --games kp_games.csv --box-cache .cache_box
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from cbb_players import load_box  # noqa: E402
from kenpom_accuracy import BE, FIRST_TEST, add_inputs, line, score, walk  # noqa: E402
from kenpom_research import build as kp_build  # noqa: E402


def trajectory(f: pd.DataFrame) -> pd.DataFrame:
    """Per (game_id, team): KenPom rating change and play vs KenPom,
    from that team's earlier games this season only."""
    rows = []
    for s, o in (("home", 1), ("away", -1)):
        rows.append(pd.DataFrame({
            "game_id": f["game_id"].astype(str), "team": f[f"{s}_team"],
            "season": f["season"], "commence": pd.to_datetime(f["commence"], utc=True),
            "em": f[f"kp_{s[0]}_em"], "pre": f[f"kp_{s[0]}_pre_em"],
            "res": o * (f["actual_m"] - f["kp_margin"]),
            "res_t": f["actual_t"] - f["kp_total"]}))
    t = pd.concat(rows).sort_values(["team", "season", "commence"])
    g = t.groupby(["team", "season"])
    t["em_chg5"] = t["em"] - g["em"].shift(5)
    t["em_vs_pre"] = t["em"] - t["pre"]
    prev = g["res"].shift(1)
    t["res_mean"] = prev.groupby([t["team"], t["season"]]).transform(
        lambda x: x.expanding().mean())
    t["res_ewm"] = prev.groupby([t["team"], t["season"]]).transform(
        lambda x: x.ewm(halflife=3).mean())
    prev_t = g["res_t"].shift(1)
    t["rest_mean"] = prev_t.groupby([t["team"], t["season"]]).transform(
        lambda x: x.expanding().mean())
    t["n_kp"] = g.cumcount()
    t = t.drop_duplicates(["game_id", "team"], keep="last")
    return t.set_index(["game_id", "team"])[
        ["em_chg5", "em_vs_pre", "res_mean", "res_ewm", "rest_mean", "n_kp"]]


def team_rows(f: pd.DataFrame, tr: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    off = ["efg", "to", "orb", "ftr", "tpa", "tp", "tp_att", "n_box"]
    de = ["d_efg", "d_to", "d_orb", "d_ftr", "d_tpa", "d_tp", "d_tp_att"]
    out = []
    for o, d, s, sign in (("h", "a", "home", 1), ("a", "h", "away", -1)):
        r = pd.DataFrame({"game_id": f["game_id"].astype(str), "season": f["season"],
                          "side": o, "idx": f.index})
        r["where"] = np.where(f["neutral"].astype(bool), 0, sign)
        for k in ("oe", "de", "t", "em", "pre_em"):
            r[f"own_{k}"] = f[f"kp_{o}_{k}"].to_numpy()
            r[f"opp_{k}"] = f[f"kp_{d}_{k}"].to_numpy()
        r["kp_pts"] = ((f["kp_total"] + sign * f["kp_margin"]) / 2).to_numpy()
        r["kp_total"] = f["kp_total"].to_numpy()
        r["kp_margin_own"] = (sign * f["kp_margin"]).to_numpy()
        for c in off:
            r[f"own_{c}"] = f[f"{o}_td_{c}"].to_numpy()
        for c in de:
            r[f"opp_{c}"] = f[f"{d}_td_{c}"].to_numpy()
            r[f"owndef_{c}"] = f[f"{o}_td_{c}"].to_numpy()
        for c in off[:-2]:
            r[f"opp_off_{c}"] = f[f"{d}_td_{c}"].to_numpy()
        for c in ("miss", "new", "miss_min", "miss_pts"):
            r[f"own_{c}"] = f[f"{o}_{c}"].to_numpy()
            r[f"opp_{c}"] = f[f"{d}_{c}"].to_numpy()
        r["own_rest"] = f[f"{s}_rest"].to_numpy() if f"{s}_rest" in f else np.nan
        r["opp_rest"] = f[f"{'away' if s == 'home' else 'home'}_rest"].to_numpy() \
            if "home_rest" in f else np.nan
        idx = list(zip(f["game_id"].astype(str), f[f"{s}_team"]))
        idx2 = list(zip(f["game_id"].astype(str), f[f"{'away' if s == 'home' else 'home'}_team"]))
        for c in tr.columns:
            r[f"own_{c}"] = tr[c].reindex(idx).to_numpy()
            r[f"opp_{c}"] = tr[c].reindex(idx2).to_numpy()
        r["month"] = f["month"].to_numpy()
        r["pts"] = (f["home_score"] if o == "h" else f["away_score"]).to_numpy()
        out.append(r)
    t = pd.concat(out, ignore_index=True)
    t["res"] = t["pts"] - t["kp_pts"]
    # Offence vs defence directly: league-relative sums.
    for x in ("efg", "to", "orb", "ftr", "tpa"):
        t[f"mx_{x}"] = t[f"own_{x}"] + t[f"opp_d_{x}"]
    feats = [c for c in t.columns if c not in ("game_id", "season", "side", "idx", "pts", "res")]
    return t, feats


def from_team(f: pd.DataFrame, t: pd.DataFrame, pred: pd.Series):
    t = t.assign(p=pred)
    h = t[t["side"] == "h"].set_index("idx")["p"].reindex(f.index)
    a = t[t["side"] == "a"].set_index("idx")["p"].reindex(f.index)
    return h - a, h + a


def top_share(f: pd.DataFrame, pm: pd.Series, pt: pd.Series) -> str:
    out = []
    for lab, pred, ln, act in (("ATS", pm, "spread_line", "actual_m"),
                               ("O/U", pt, "total_line", "actual_t")):
        gap = pred - f[ln]
        res = np.sign(f[act] - f[ln]) * np.sign(gap)
        ok = gap.notna() & (res != 0) & f[ln].notna()
        for q in (0.10, 0.20):
            parts = []
            for s in sorted(f.loc[ok, "season"].unique()):
                m = ok & (f["season"] == s)
                cut = gap[m].abs().quantile(1 - q)
                parts.append(res[m & (gap.abs() >= cut)])
            v = pd.concat(parts)
            out.append(f"{lab} top {int(q * 100)}% {(v > 0).mean():.1%} (n={len(v)})")
    return "      " + " | ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="kp_games.csv")
    ap.add_argument("--box-cache", default=".cache_box")
    a = ap.parse_args()
    from cbb_data import load_games
    fr = pd.read_csv(a.games, low_memory=False)
    fr = fr[fr["completed"].astype(bool) & fr["spread_line"].notna()
            & fr["kp_margin"].notna() & fr["kp_total"].notna()]
    f = kp_build(fr).reset_index(drop=True)
    g = load_games(int(f["season"].min()) - 1)
    g["game_id"] = g["game_id"].astype(str)
    p = load_box(g, cache_dir=a.box_cache)
    groups: dict = {}
    f = add_inputs(f, g, p, groups)
    tr = trajectory(f)
    test = f["season"] >= FIRST_TEST
    t = f[test]
    print(f"{int(test.sum())} test games ({FIRST_TEST}+), fitted on earlier seasons "
          f"only. Break-even {BE:.1%}.\n")

    def report(label, pm, pt, ref=None):
        print(line(label, score(t, pm[test], pt[test]), ref))
        print(top_share(t, pm[test], pt[test]))

    print(line("closing line", score(t, t["spread_line"], t["total_line"])))
    ref = score(t, t["kp_margin"], t["kp_total"])
    report("KenPom as published", f["kp_margin"], f["kp_total"])

    # Game-level residual model with every earlier input (the 'all' row).
    f["em_m"] = f["actual_m"] - f["kp_margin"]
    f["em_t"] = f["actual_t"] - f["kp_total"]
    base = ["kp_margin", "kp_total", "kp_wp", "kp_tempo", "kp_h_em", "kp_a_em",
            "kp_h_oe", "kp_a_oe", "kp_h_de", "kp_a_de", "kp_h_pre_em", "kp_a_pre_em"]
    form = [c for c in f.columns if (c[:2] in ("h_", "a_") and c.endswith(("_3", "_5")))
            or c.startswith(("h_streak", "a_streak"))]
    rest = [c for c in ("home_rest", "away_rest", "min_n", "neutral_f", "month") if c in f]
    pace = ["kp_h_t", "kp_a_t", "tempo_diff", "tempo_avg"]
    allc = sorted(set(groups["missing"] + groups["matchup"] + groups["shooting"]
                      + form + rest + pace))
    gm = f["kp_margin"] + walk(f, base + allc, "em_m")
    gt = f["kp_total"] + walk(f, base + allc, "em_t")
    report("game model (all)", gm, gt, ref)

    # B: trajectory added to the game model.
    tj = []
    for s in ("home", "away"):
        idx = list(zip(f["game_id"].astype(str), f[f"{s}_team"]))
        for c in tr.columns:
            f[f"{s[0]}_tj_{c}"] = tr[c].reindex(idx).to_numpy()
            tj.append(f"{s[0]}_tj_{c}")
    f["tj_res_diff"] = f["h_tj_res_mean"] - f["a_tj_res_mean"]
    f["tj_chg_diff"] = f["h_tj_em_chg5"] - f["a_tj_em_chg5"]
    tj += ["tj_res_diff", "tj_chg_diff"]
    report("B trajectory only", f["kp_margin"] + walk(f, base + tj, "em_m"),
           f["kp_total"] + walk(f, base + tj, "em_t"), ref)
    bm = f["kp_margin"] + walk(f, base + allc + tj, "em_m")
    bt = f["kp_total"] + walk(f, base + allc + tj, "em_t")
    report("B game model + traj", bm, bt, ref)

    # A: team-points model.
    td, feats = team_rows(f, tr)
    print(f"\n  team rows: {len(td)}, {len(feats)} inputs")
    am, at = from_team(f, td, td["kp_pts"] + walk(td, feats, "res"))
    report("A team-points model", am, at, ref)
    dm, dt = from_team(f, td, walk(td, feats, "pts"))
    report("A direct (no KenPom base)", dm, dt, ref)

    # C: blends.
    report("C blend A + game", (am + bm) / 2, (at + bt) / 2, ref)
    report("C blend A + game + KP", (am + bm + f["kp_margin"]) / 3,
           (at + bt + f["kp_total"]) / 3, ref)

    print("\n(bracket: change in MAE vs KenPom as published; negative = more "
          "accurate. The line's MAE is the bar to clear.)")
    # Does KenPom under-react? simple correlations in test seasons.
    t = f[test]
    for c in ("tj_res_diff", "tj_chg_diff"):
        x = t[c]
        ok = x.notna()
        print(f"  corr({c}, result - KenPom) = "
              f"{np.corrcoef(x[ok], (t['actual_m'] - t['kp_margin'])[ok])[0, 1]:+.3f}, "
              f"vs result - line = "
              f"{np.corrcoef(x[ok], (t['actual_m'] - t['spread_line'])[ok])[0, 1]:+.3f}")


if __name__ == "__main__":
    main()
