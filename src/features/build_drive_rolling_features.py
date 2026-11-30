"""
Builds pre-game, recency-weighted rolling drive-outcome-rate features per
team, using the same leakage-safe EWM+shift pattern as build_rolling_features.py.
Foundation for the Monte Carlo drive simulator.

Run: python src/features/build_drive_rolling_features.py
Output: data/processed/team_drive_rolling_features.parquet
"""

import pandas as pd
from pathlib import Path
import yaml

from src.features.build_team_game_stats import TEAM_CODE_MAP

DRIVE_STAT_COLS = [
    "off_touchdown_rate",
    "off_field_goal_rate",
    "off_punt_rate",
    "off_turnover_rate",
    "off_turnover_on_downs_rate",
    "off_missed_field_goal_rate",
    "off_end_of_half_rate",
    "off_opp_touchdown_rate",
    "off_safety_rate",
    "def_touchdown_rate",
    "def_field_goal_rate",
    "def_punt_rate",
    "def_turnover_rate",
    "def_turnover_on_downs_rate",
    "def_missed_field_goal_rate",
    "def_end_of_half_rate",
    "def_opp_touchdown_rate",
    "def_safety_rate",
    "n_drives",
    "n_drives_faced",
]


def load_config():
    with open("config.yaml") as f:
        return yaml.safe_load(f)


def is_finale_week(season: int, week: int) -> bool:
    """Regular-season finale: week 17 for 2019-2020 (16-game era), week 18 for 2021+ (17-game era)."""
    return week == (17 if season in (2019, 2020) else 18)


def add_pregame_rolling_drive_features(
    group: pd.DataFrame, halflife_days: float
) -> pd.DataFrame:
    group = group.sort_values("gameday").reset_index(drop=True)
    finale_mask = group.apply(lambda r: is_finale_week(r["season"], r["week"]), axis=1)

    for col in DRIVE_STAT_COLS:
        masked_series = group[col].where(~finale_mask)
        # ignore_na=False: a game N days old weighs 0.5 ** (N / halflife)
        # whatever sits between -- masked finales and unplayed rows included.
        # It was True until 2026-10-04, which skips the decay across every
        # NaN row, so the documented calendar half-life was not what was
        # computed (88% of rows differed, by 0.03 points on average).
        ewm = masked_series.ewm(
            halflife=pd.Timedelta(days=halflife_days),
            times=group["gameday"],
            ignore_na=False,
        ).mean()
        group[f"pregame_{col}"] = ewm.shift(1)
    return group


def unplayed_team_games(played: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """Team-game rows for every scheduled game that has no drive stats yet.

    drive_stats.parquet comes from play-by-play, so it only has games that
    already happened -- and without a row for next week's game there is nowhere
    to attach a pregame feature, so no drive model could forecast an unplayed
    game at all. build_team_game_stats avoids this by starting from the
    schedule; this does the same for the drive features.

    Every such game gets a row. Until 2026-11-30 only games dated AFTER the
    last played one did, and a date is a whole day: once a game day's early
    games had their plays, its later ones were dated ON the last played day,
    not after it, and got no row. Any run in that window failed
    tests/test_drive_model_table.py and forecast nothing (2026-11-15 SNF,
    Thanksgiving's last two games, 2026-11-29 SNF).

    A row anywhere is safe: its stats are NaN, so it receives a pregame value
    and contributes nothing, and the EWM decays by calendar time across NaN rows
    (ignore_na=False), so no other row's value moves.
    tests/test_drive_rolling_leakage.py checks both halves.
    """
    todo = sched[~sched["game_id"].isin(played["game_id"])]
    rows = pd.concat(
        [
            todo[["game_id", "season", "week", "gameday", side]].rename(
                columns={side: "team"}
            )
            for side in ("home_team", "away_team")
        ],
        ignore_index=True,
    )
    rows["team"] = rows["team"].replace(TEAM_CODE_MAP)
    return rows


def main():
    cfg = load_config()
    halflife_days = cfg["training"]["recency_half_life_weeks"] * 7

    drive_stats = pd.read_parquet("data/processed/drive_stats.parquet")
    # season/week are required by is_finale_week() in
    # add_pregame_rolling_drive_features -- drive_stats.parquet carries neither,
    # so they must come from schedules. Omitting them made this stage crash on
    # every run from commit 2dc3f67 until it was caught by build_all.py.
    schedules = pd.read_parquet("data/raw/schedules.parquet")
    schedules["gameday"] = pd.to_datetime(schedules["gameday"])

    df = drive_stats.merge(
        schedules[["game_id", "season", "week", "gameday"]], on="game_id", how="inner"
    )
    df = pd.concat([df, unplayed_team_games(df, schedules)], ignore_index=True)

    pieces = []
    for team, group in df.groupby("team"):
        piece = add_pregame_rolling_drive_features(group.copy(), halflife_days)
        pieces.append(piece)
    result = pd.concat(pieces, ignore_index=True)

    out_path = Path("data/processed/team_drive_rolling_features.parquet")
    result.to_parquet(out_path, index=False)
    print(
        f"Built drive rolling features for {result['team'].nunique()} teams, {len(result)} rows"
    )
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
