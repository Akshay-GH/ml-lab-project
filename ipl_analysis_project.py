"""
IPL Dataset Analysis Project

This script performs complete data analysis on:
- matches.csv
- players.csv
- deliveries.csv

It covers loading, cleaning, filtering, merging, reshaping,
analysis, visualization, and final conclusions.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def print_section(title: str) -> None:
    """Print a formatted section heading for readability."""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def load_data(base_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all required IPL datasets."""
    matches_path = base_path / "matches.csv"
    players_path = base_path / "players.csv"
    deliveries_path = base_path / "deliveries.csv"

    matches_df = pd.read_csv(matches_path)
    players_df = pd.read_csv(players_path)
    deliveries_df = pd.read_csv(deliveries_path)

    return matches_df, players_df, deliveries_df


def clean_data(
    matches_df: pd.DataFrame, players_df: pd.DataFrame, deliveries_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Check and handle missing values for all datasets."""
    print_section("B) Data Cleaning - Missing Values")

    print("Missing values in matches dataset:")
    print(matches_df.isnull().sum())

    print("\nMissing values in players dataset:")
    print(players_df.isnull().sum())

    print("\nMissing values in deliveries dataset:")
    print(deliveries_df.isnull().sum())

    # For categorical columns, fill with placeholders.
    matches_df = matches_df.fillna({"winner": "No Result", "venue": "Unknown Venue"})
    players_df = players_df.fillna({"team": "Unknown Team", "role": "Unknown Role"})

    # Drop delivery rows where essential keys are missing.
    deliveries_df = deliveries_df.dropna(subset=["match_id", "batsman", "runs"])

    print("\nAfter handling missing values:")
    print("matches missing values:")
    print(matches_df.isnull().sum())
    print("\nplayers missing values:")
    print(players_df.isnull().sum())
    print("\ndeliveries missing values:")
    print(deliveries_df.isnull().sum())

    return matches_df, players_df, deliveries_df


def filter_data(
    matches_df: pd.DataFrame, players_df: pd.DataFrame, deliveries_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform required filtering operations."""
    print_section("C) Data Filtering")

    team_name = "CSK"
    csk_wins = matches_df[matches_df["winner"].str.upper() == team_name]
    print(f"Matches won by {team_name}: {len(csk_wins)}")
    print(csk_wins.head())

    batsmen = players_df[players_df["role"].str.contains("Batsman", case=False, na=False)]
    print(f"\nPlayers with role containing 'Batsman': {len(batsmen)}")
    print(batsmen.head())

    big_hits = deliveries_df[deliveries_df["runs"] > 4]
    print(f"\nDeliveries with runs > 4: {len(big_hits)}")
    print(big_hits.head())

    return csk_wins, batsmen, big_hits


def merge_data(
    matches_df: pd.DataFrame, players_df: pd.DataFrame, deliveries_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform required merging operations."""
    print_section("D) Data Merging")

    # Merge matches with deliveries on match_id.
    match_delivery_merged = pd.merge(
        deliveries_df,
        matches_df,
        on="match_id",
        how="left",
        suffixes=("_delivery", "_match"),
    )

    # deliveries.csv does not include player_id, so merge using batsman name.
    player_delivery_merged = pd.merge(
        deliveries_df,
        players_df,
        left_on="batsman",
        right_on="player_name",
        how="left",
    )

    print("Merged matches + deliveries shape:", match_delivery_merged.shape)
    print("Merged players + deliveries shape:", player_delivery_merged.shape)
    print("\nSample merged data (matches + deliveries):")
    print(match_delivery_merged.head())

    return match_delivery_merged, player_delivery_merged


def reshape_data(deliveries_df: pd.DataFrame, match_delivery_merged: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use groupby and pivot_table for reshaping and aggregation."""
    print_section("E) Data Reshaping")

    total_runs_by_batsman = (
        deliveries_df.groupby("batsman", as_index=False)["runs"].sum().sort_values(by="runs", ascending=False)
    )

    team_runs_pivot = pd.pivot_table(
        match_delivery_merged,
        values="runs",
        index="winner",
        aggfunc="sum",
        fill_value=0,
    ).sort_values(by="runs", ascending=False)

    print("Total runs by each batsman (top rows):")
    print(total_runs_by_batsman.head())

    print("\nPivot table: total runs by winning team:")
    print(team_runs_pivot.head())

    return total_runs_by_batsman, team_runs_pivot


def analyze_data(
    matches_df: pd.DataFrame,
    deliveries_df: pd.DataFrame,
    total_runs_by_batsman: pd.DataFrame,
) -> tuple[pd.DataFrame, str, float]:
    """Run core analysis and print insights."""
    print_section("F) Data Analysis")

    top_5_batsmen = total_runs_by_batsman.head(5)
    print("Top 5 batsmen by total runs:")
    print(top_5_batsmen)

    team_with_most_wins = matches_df["winner"].value_counts().idxmax()
    wins_count = matches_df["winner"].value_counts().max()
    print(f"\nTeam with most wins: {team_with_most_wins} ({wins_count} wins)")

    # Average total runs scored per match from deliveries.
    runs_per_match = deliveries_df.groupby("match_id")["runs"].sum()
    avg_runs_per_match = runs_per_match.mean()
    print(f"Average runs per match: {avg_runs_per_match:.2f}")

    return top_5_batsmen, team_with_most_wins, avg_runs_per_match


def visualize_results(top_5_batsmen: pd.DataFrame, matches_df: pd.DataFrame) -> None:
    """Create required visualizations."""
    print_section("G) Visualization")

    sns.set_style("whitegrid")
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    sns.barplot(
        data=top_5_batsmen,
        x="runs",
        y="batsman",
        hue="batsman",
        palette="viridis",
        legend=False,
    )
    plt.title("Top 5 Batsmen by Runs")
    plt.xlabel("Total Runs")
    plt.ylabel("Batsman")

    plt.subplot(1, 2, 2)
    wins_by_team = matches_df["winner"].value_counts().reset_index()
    wins_by_team.columns = ["team", "wins"]
    sns.barplot(
        data=wins_by_team,
        x="wins",
        y="team",
        hue="team",
        palette="mako",
        legend=False,
    )
    plt.title("Wins by Team")
    plt.xlabel("Number of Wins")
    plt.ylabel("Team")

    plt.tight_layout()
    output_file = Path("ipl_analysis_plots.png")
    plt.savefig(output_file, dpi=150)
    print(f"Plots saved to: {output_file.resolve()}")
    plt.show()


def print_conclusion(
    top_5_batsmen: pd.DataFrame,
    team_with_most_wins: str,
    avg_runs_per_match: float,
) -> None:
    """Print a concise project conclusion."""
    print_section("H) Conclusion")

    top_batsman_name = top_5_batsmen.iloc[0]["batsman"]
    top_batsman_runs = top_5_batsmen.iloc[0]["runs"]

    print("1. Batting Performance:")
    print(f"   {top_batsman_name} is the highest run-scorer with {top_batsman_runs} runs.")

    print("2. Team Dominance:")
    print(f"   {team_with_most_wins} has won the most matches in the dataset.")

    print("3. Scoring Trend:")
    print(f"   The average total runs scored per match is {avg_runs_per_match:.2f}.")

    print("\nOverall, this analysis highlights key player and team performances using")
    print("pandas-based filtering, merging, reshaping, and aggregation techniques.")


def main() -> None:
    """Execute end-to-end IPL analysis workflow."""
    print_section("IPL Data Analysis Project (Pandas)")

    base_path = Path(__file__).resolve().parent

    # A) Data Loading
    print_section("A) Data Loading")
    matches_df, players_df, deliveries_df = load_data(base_path)

    print("matches.csv (first 5 rows):")
    print(matches_df.head())
    print("\nplayers.csv (first 5 rows):")
    print(players_df.head())
    print("\ndeliveries.csv (first 5 rows):")
    print(deliveries_df.head())

    matches_df, players_df, deliveries_df = clean_data(matches_df, players_df, deliveries_df)

    filter_data(matches_df, players_df, deliveries_df)

    match_delivery_merged, _ = merge_data(matches_df, players_df, deliveries_df)

    total_runs_by_batsman, _ = reshape_data(deliveries_df, match_delivery_merged)

    top_5_batsmen, team_with_most_wins, avg_runs_per_match = analyze_data(
        matches_df, deliveries_df, total_runs_by_batsman
    )

    visualize_results(top_5_batsmen, matches_df)

    print_conclusion(top_5_batsmen, team_with_most_wins, avg_runs_per_match)


if __name__ == "__main__":
    main()
