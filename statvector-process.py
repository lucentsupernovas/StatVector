import os
import numpy as np
import pandas as pd

model = np.load("pca_elo_model.npz")
PROJ_MATRIX = model["proj_matrix"]
PROJ_OFFSET = model["proj_offset"]
GLOBAL_MEAN = model["global_dim_mean"]
GLOBAL_STD = model["global_dim_std"]
DIM_IMPORTANCE = model["dim_importance"]

n_dims = len(DIM_IMPORTANCE)
dim_scale_weight = DIM_IMPORTANCE * n_dims
dim_cols = [f"dim_{i+1}" for i in range(n_dims)]

PLAYER_FILE = "players_state.parquet"
INITIAL_ELO = 0.0
K_MULTIPLIER = 20.0   # multiplier to adjust to bounds

GLICKO_UNCERTAINTY = 2.5
UNCERTAINTY_HALFLIFE = 10.0

def load_players_from_file(player_ids):
    if os.path.exists(PLAYER_FILE):
        df = pd.read_parquet(PLAYER_FILE)
        if "games" not in df.columns:
            df["games"] = 0
    else:
        df = pd.DataFrame(columns=dim_cols + ["elo", "games"], dtype=np.float64)
    missing = [pid for pid in player_ids if pid not in df.index]
    if missing:
        new_rows = pd.DataFrame(1.0 / n_dims, index=missing, columns=dim_cols, dtype=np.float64)
        new_rows["elo"] = INITIAL_ELO
        new_rows["games"] = 0
        df = pd.concat([df, new_rows])
    return df

def save_players(df):
    df.to_parquet(PLAYER_FILE)


def matchup_pred(team_a_idx, team_b_idx, player_weights, player_elo): # prediction of matchup to estimate wr %
    rel_elo_a = (player_elo[team_a_idx] - INITIAL_ELO)[:, None]
    rel_elo_b = (player_elo[team_b_idx] - INITIAL_ELO)[:, None]

    team_a_vec = (player_weights[team_a_idx] * rel_elo_a).sum(axis=0)
    team_b_vec = (player_weights[team_b_idx] * rel_elo_b).sum(axis=0)

    scale = 400.0 * (len(team_a_idx) / n_dims) # autoscale
    diff = team_a_vec - team_b_vec
    prob_a = 1.0 / (1.0 + np.power(10.0, -diff / scale))
    return prob_a, 1.0 - prob_a


def update_post_game( # rectifying elo by comparing prediction to reality
    team_a_idx,
    team_b_idx,
    stats_a,
    stats_b,
    points_a,
    points_b,
    player_weights,
    player_elo,
    player_games,
    weight_lr=0.15,
):
    prob_a, prob_b = matchup_pred(team_a_idx, team_b_idx, player_weights, player_elo)
    game_won_a = points_a > points_b

    k_factor = K_MULTIPLIER * len(team_a_idx) * n_dims # autoscaled

    perf_a = np.maximum(stats_a @ PROJ_MATRIX + PROJ_OFFSET, 0.0)
    perf_b = np.maximum(stats_b @ PROJ_MATRIX + PROJ_OFFSET, 0.0)
    actual_a = perf_a.sum(axis=0)
    actual_b = perf_b.sum(axis=0)
    denom = actual_a + actual_b
    outcome_a = np.where(denom == 0.0, 0.5, actual_a / np.where(denom == 0.0, 1.0, denom))
    outcome_b = 1.0 - outcome_a

    round_ratio_a = np.clip(points_a / (points_a + points_b), 0.1, 0.9)
    round_ratio_b = 1.0 - round_ratio_a

    def apply_team_update(idx, perf, outcome, expected, game_won, round_ratio): # z score softmax
        dim_won = outcome > 0.5
        align_mask = (game_won & dim_won) | (~game_won & ~dim_won)
        margin_boost = 1.0 + abs(round_ratio - 0.5)
        mult = np.where(align_mask, margin_boost, 1.0 / margin_boost)
        team_dim_delta = k_factor * (outcome - expected) * mult * dim_scale_weight

        team_z = (perf - GLOBAL_MEAN) / GLOBAL_STD
        alpha = 0.5
        exp_pos = np.exp(alpha * (team_z - team_z.max(axis=0)))
        contrib_share = exp_pos / exp_pos.sum(axis=0)
        exp_neg = np.exp(alpha * (-team_z - (-team_z).max(axis=0)))
        inv_share = exp_neg / exp_neg.sum(axis=0)
        allocation = np.where(team_dim_delta > 0.0, contrib_share, inv_share)

        w = player_weights[idx] # update elo
        u_mult = 1.0 + (GLICKO_UNCERTAINTY - 1.0) * np.exp(-0.0693 * player_games[idx] / (UNCERTAINTY_HALFLIFE / 10.0))
        elo_deltas = (allocation * team_dim_delta * w).sum(axis=1) * u_mult
        player_elo[idx] = np.maximum(player_elo[idx] + elo_deltas, 0.0)
        player_games[idx] += 1

        norm_perf = perf / np.where(GLOBAL_MEAN == 0.0, 1.0, GLOBAL_MEAN)
        row_sums = norm_perf.sum(axis=1, keepdims=True)
        match_l1 = norm_perf / np.where(row_sums == 0.0, 1.0, row_sums)
        blended = (1.0 - weight_lr) * w + weight_lr * match_l1
        player_weights[idx] = blended / blended.sum(axis=1, keepdims=True)

    apply_team_update(team_a_idx, perf_a, outcome_a, prob_a, game_won_a, round_ratio_a)
    apply_team_update(team_b_idx, perf_b, outcome_b, prob_b, not game_won_a, round_ratio_b)


# masterfunction
def compute_elo(team_a_ids, team_b_ids, points_a, points_b, stats_a, stats_b):
    players_df = load_players_from_file(team_a_ids + team_b_ids)
    id_to_idx = {pid: i for i, pid in enumerate(players_df.index)}
    team_a_idx = np.array([id_to_idx[pid] for pid in team_a_ids], dtype=np.int64)
    team_b_idx = np.array([id_to_idx[pid] for pid in team_b_ids], dtype=np.int64)
    player_weights = players_df[dim_cols].to_numpy(dtype=np.float64, copy=True)
    player_elo = players_df["elo"].to_numpy(dtype=np.float64, copy=True)
    player_games = players_df["games"].to_numpy(dtype=np.float64, copy=True)

    update_post_game(
        team_a_idx,
        team_b_idx,
        stats_a,
        stats_b,
        points_a=points_a,
        points_b=points_b,
        player_weights=player_weights,
        player_elo=player_elo,
        player_games=player_games,
    )

    players_df[dim_cols] = player_weights
    players_df["elo"] = player_elo
    players_df["games"] = player_games
    save_players(players_df)
    print(players_df.round(3))


# testing
if __name__ == "__main__":
    team_a_ids = ["Player_1", "Player_2", "Player_3", "Player_4", "Player_5"]
    team_b_ids = ["Player_6", "Player_7", "Player_8", "Player_9", "Player_10"]
    stats_a = np.array(
        [
            [24.0, 5.0, 3900.0],
            [18.0, 8.0, 3100.0],
            [16.0, 9.0, 2800.0],
            [15.0, 6.0, 2600.0],
            [14.0, 7.0, 2400.0],
        ],
        dtype=np.float64,
    )
    stats_b = np.array(
        [
            [12.0, 11.0, 2200.0],
            [14.0, 6.0, 2500.0],
            [16.0, 5.0, 2700.0],
            [15.0, 4.0, 2600.0],
            [11.0, 5.0, 2100.0],
        ],
        dtype=np.float64,
    )
    points_a = 13
    points_b = 7

    compute_elo(team_a_ids, team_b_ids, points_a, points_b, stats_a, stats_b)
