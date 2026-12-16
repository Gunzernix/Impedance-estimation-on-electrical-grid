#01_training_and_validation.py
# ==================================================
# Cable type reconstruction - Monte Carlo validation
# ==================================================
# For each seed:
#   1. Split the known segments into training (Y) and test (X) data
#   2. Estimate P(C_i | C_{i-1}) with MLE on Y only
#   3. Reconstruct X (and the truly unknown segments) by sampling from the
#      estimated probability distributions, following the chain from the root
#   4. Evaluate on X
# Finally the metrics are summarised across all seeds.

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.stats import t
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
)


# --------------------------------------------------
# Settings
# --------------------------------------------------

TEST_SIZES = (0.65, 0.40, 0.15)
N_SIMULATIONS = 1000          # number of seeds
BASE_SEED = 0                # seeds = BASE_SEED, ..., BASE_SEED + N_SIMULATIONS - 1

# Labels that are NOT real cable types (compared in lower case)
invalid_labels = {"asset", "unknown", "not available"}

# True : segments without usable transition data get the most common training type
# False: such segments are left unreconstructed
USE_FALLBACK = True


# --------------------------------------------------
# Step 1: Load files
# --------------------------------------------------
base_path = Path("100topologier")

grid_folders = sorted(
    folder for folder in base_path.iterdir()
    if folder.is_dir()
    and (folder / "segments.csv").exists()
    and (folder / "edges.csv").exists()
    and (folder / "nodes.csv").exists()
)

print(f"Found {len(grid_folders)} complete topologies")

all_segments, all_edges, all_nodes = [], [], []

for folder in grid_folders:
    edges = pd.read_csv(folder / "edges.csv")
    segments = pd.read_csv(folder / "segments.csv")
    nodes = pd.read_csv(folder / "nodes.csv")

    grid_id = folder.name.replace("grid_", "")
    segments["grid_id"] = grid_id
    edges["grid_id"] = grid_id
    nodes["grid_id"] = grid_id

    all_segments.append(segments)
    all_edges.append(edges)
    all_nodes.append(nodes)

all_segments = pd.concat(all_segments, ignore_index=True)
all_edges = pd.concat(all_edges, ignore_index=True)
all_nodes = pd.concat(all_nodes, ignore_index=True)


# --------------------------------------------------
# Step 1.1: Known and unknown cable types
# --------------------------------------------------
# "Unknown" is defined ONCE; "known" is its complement.

unknown_mask = (
    all_segments["type_description_raw"].isna()
    | all_segments["type_description_raw"]
        .astype(str).str.strip().str.lower().isin(invalid_labels)
    | (all_segments["description_status"] == "unknown")
)

n_total = len(all_segments)
known_idx = np.where(~unknown_mask.to_numpy())[0]

print(f"\nTotal segments:   {n_total}")
print(f"Known segments:   {len(known_idx)}")
print(f"Unknown segments: {int(unknown_mask.sum())}")

# Cable types and integer codes (-1 = unknown)
cable_types = sorted(
    all_segments.loc[~unknown_mask, "type_description_raw"].unique()
)
K = len(cable_types)
type_pos = {t: i for i, t in enumerate(cable_types)}

code = (
    all_segments["type_description_raw"].map(type_pos)
    .where(~unknown_mask, -1)
    .fillna(-1)
    .astype(int)
    .to_numpy()
)

# Arrays used for impedance evaluation
length_arr = all_segments["length_m"].to_numpy(dtype=float)
r_arr = all_segments["r_raw"].to_numpy(dtype=float)
x_arr = all_segments["x_raw"].to_numpy(dtype=float)

# Fixed RMS reference from the known, actual cable impedances for NRMSE.
known_impedance_valid = (
    (length_arr[known_idx] > 0)
    & np.isfinite(r_arr[known_idx])
    & np.isfinite(x_arr[known_idx])
)
if known_impedance_valid.any():
    r_reference_rms = np.sqrt(np.mean(r_arr[known_idx][known_impedance_valid] ** 2))
    x_reference_rms = np.sqrt(np.mean(x_arr[known_idx][known_impedance_valid] ** 2))
else:
    r_reference_rms = x_reference_rms = np.nan


# --------------------------------------------------
# Step 2: Network structure (independent of the seed, built once)
# --------------------------------------------------

if all_segments.duplicated(["grid_id", "edge_id", "position"]).any():
    raise ValueError("Segment identifiers are not unique.")

index_by_key = {
    key: i for i, key in enumerate(
        zip(all_segments["grid_id"], all_segments["edge_id"], all_segments["position"])
    )
}

edge_sequences = {}
directed_edges = []

for grid_id in all_edges["grid_id"].unique():

    edges = all_edges[all_edges["grid_id"] == grid_id]
    nodes = all_nodes[all_nodes["grid_id"] == grid_id]
    segments = all_segments[all_segments["grid_id"] == grid_id]

    root_nodes = nodes[nodes["is_root"] == True]["node_id"].tolist()
    if len(root_nodes) != 1:
        raise ValueError(f"Topology {grid_id} has {len(root_nodes)} root nodes.")
    root = root_nodes[0]

    adjacency = {}
    for edge in edges.itertuples():
        adjacency.setdefault(edge.from_node, []).append((edge.to_node, edge.edge_id))
        adjacency.setdefault(edge.to_node, []).append((edge.from_node, edge.edge_id))

    # BFS from the root
    visited = {root}
    queue = [root]
    while queue:
        current = queue.pop(0)
        for nxt, edge_id in adjacency.get(current, []):
            if nxt in visited:
                continue
            visited.add(nxt)
            queue.append(nxt)
            directed_edges.append({
                "grid_id": grid_id, "edge_id": edge_id,
                "parent_node": current, "child_node": nxt,
            })

    if len(visited) != len(nodes):
        raise ValueError(f"Topology {grid_id} is not fully connected.")

    for edge in edges.itertuples():
        edge_segments = segments[segments["edge_id"] == edge.edge_id]
        edge_sequences[(grid_id, edge.edge_id)] = edge_segments.sort_values("position")

directed_edges = pd.DataFrame(directed_edges)

# Reverse segment order when the edge points against the root direction
for edge in directed_edges.itertuples():
    key = (edge.grid_id, edge.edge_id)
    original_edge = all_edges[
        (all_edges["grid_id"] == edge.grid_id)
        & (all_edges["edge_id"] == edge.edge_id)
    ].iloc[0]
    if edge.parent_node == original_edge["to_node"]:
        edge_sequences[key] = edge_sequences[key].sort_values("position", ascending=False)

incoming_edge = {
    (row.grid_id, row.child_node): row.edge_id
    for row in directed_edges.itertuples()
}


# --------------------------------------------------
# Step 2.1: Processing order and previous segment
# --------------------------------------------------
# order[k]  : segment index, in BFS order from the root
# prev[k]   : index of its previous segment (-1 = none)

order, prev = [], []

for edge in directed_edges.itertuples():
    g, e = edge.grid_id, edge.edge_id
    positions = edge_sequences[(g, e)]["position"].tolist()

    # Last segment on the edge entering this edge
    parent_last = -1
    parent_edge_id = incoming_edge.get((g, edge.parent_node))
    if parent_edge_id is not None:
        parent_seq = edge_sequences[(g, parent_edge_id)]
        if len(parent_seq) > 0:
            parent_last = index_by_key[(g, parent_edge_id, parent_seq["position"].iloc[-1])]

    for i, pos in enumerate(positions):
        order.append(index_by_key[(g, e, pos)])
        prev.append(index_by_key[(g, e, positions[i - 1])] if i > 0 else parent_last)

order = np.array(order)
prev = np.array(prev)
has_prev = prev >= 0
prev_safe = np.where(has_prev, prev, 0)

print(f"Segments in processing order: {len(order)} / {n_total}")


# --------------------------------------------------
# Step 3: One simulation (one seed)
# --------------------------------------------------

all_idx = np.arange(n_total)

# Fixed empirical cable-type distribution for the lower random baseline.
global_counts = np.bincount(code[known_idx], minlength=K)
global_dist = global_counts / global_counts.sum()

# Estimate one transition matrix from all real segments with known cable types.
known_transition_mask = (
    has_prev
    & (code[order] >= 0)
    & (code[prev_safe] >= 0)
)
global_transition_counts = np.zeros((K, K))
np.add.at(
    global_transition_counts,
    (code[prev[known_transition_mask]], code[order[known_transition_mask]]),
    1,
)
global_row_totals = global_transition_counts.sum(axis=1, keepdims=True)
global_P = np.divide(
    global_transition_counts,
    global_row_totals,
    out=np.full_like(global_transition_counts, np.nan),
    where=global_row_totals > 0,
)


def generate_synthetic_codes(seed):
    """Generate one fully labelled synthetic dataset from the global Markov model."""
    rng = np.random.default_rng(seed)
    synthetic_code = np.full(n_total, -1, dtype=int)

    for cur, prv in zip(order, prev):
        if prv >= 0 and not np.isnan(global_P[synthetic_code[prv]]).all():
            probabilities = global_P[synthetic_code[prv]]
        else:
            # Start each root branch from the empirical cable-type distribution.
            probabilities = global_dist

        synthetic_code[cur] = rng.choice(K, p=probabilities)

    return synthetic_code


SYNTHETIC_DATA_SEED = BASE_SEED + 9_000_000
synthetic_code = generate_synthetic_codes(SYNTHETIC_DATA_SEED)
print("Generated synthetic cable labels for the upper reference.")


def run_one_seed(
    seed,
    test_size,
    truth_code=code,
    split_pool=known_idx,
    calculate_impedance=True,
):

    # 3.1: Split the selected labelled segments into training (Y) and test (X)
    train_idx, test_idx = train_test_split(
        split_pool, test_size=test_size, random_state=seed, shuffle=True
    )
    is_train = np.zeros(n_total, dtype=bool)
    is_train[train_idx] = True

    # 3.2: Count transitions where BOTH segments are in the training set
    m = has_prev & is_train[order] & is_train[prev_safe[np.arange(len(order))]]
    counts = np.zeros((K, K))
    np.add.at(counts, (truth_code[prev[m]], truth_code[order[m]]), 1)

    # 3.3: MLE: P(C_i | C_{i-1}); rows without data stay NaN
    row_tot = counts.sum(axis=1, keepdims=True)
    P = np.divide(counts, row_tot, out=np.full_like(counts, np.nan), where=row_tot > 0)
    row_ok = ~np.isnan(P).all(axis=1)

    # Approximate 95% Wald confidence intervals for each transition probability.
    z = 1.96
    n_transitions = row_tot.astype(float)
    p_values = np.nan_to_num(P)
    standard_error = np.sqrt(
        p_values * (1 - p_values) / np.maximum(n_transitions, 1)
    )
    wald_lower = np.where(
        n_transitions > 0, p_values - z * standard_error, np.nan
    )
    wald_upper = np.where(
        n_transitions > 0, p_values + z * standard_error, np.nan
    )
    wald_width = wald_upper - wald_lower

    P0 = np.nan_to_num(P)

    # Overall training distribution (fallback)
    train_dist = np.bincount(truth_code[train_idx], minlength=K) / len(train_idx)

    # 3.4: Reconstruct in BFS order by sampling from each probability vector
    resolved = np.where(is_train, truth_code, -1)
    pred = np.full(n_total, -1)
    prediction_rng = np.random.default_rng(seed + 1_000_000)

    for cur, prv in zip(order, prev):

        if is_train[cur]:
            continue

        pc = resolved[prv] if prv >= 0 else -1

        if pc >= 0 and row_ok[pc]:
            p = P0[pc]
        elif USE_FALLBACK:
            p = train_dist
        else:
            continue

        # Draw one cable type according to the estimated probabilities.
        k = int(prediction_rng.choice(K, p=p))
        resolved[cur] = k
        pred[cur] = k

    # 3.5: Evaluate on the test set (only reconstructed segments)
    te = test_idx[pred[test_idx] >= 0]
    y_true, y_pred = truth_code[te], pred[te]
    labels = list(range(K))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pred_n, act_n = cm.sum(axis=0), cm.sum(axis=1)

    bias_cls = pred_n / len(te) - act_n / len(te)

    mse_r = mse_x = np.nan
    if calculate_impedance:
        # Impedance constants are estimated from the real training set only.
        v = is_train & (length_arr > 0) & (r_arr > 0) & (x_arr > 0)
        cnt = np.bincount(truth_code[v], minlength=K)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_const = np.divide(
                np.bincount(
                    truth_code[v], weights=(r_arr / length_arr)[v], minlength=K
                ),
                cnt, out=np.full(K, np.nan), where=cnt > 0)
            x_const = np.divide(
                np.bincount(
                    truth_code[v], weights=(x_arr / length_arr)[v], minlength=K
                ),
                cnt, out=np.full(K, np.nan), where=cnt > 0)

        r_hat = r_const[y_pred] * length_arr[te]
        x_hat = x_const[y_pred] * length_arr[te]
        ok = (
            (length_arr[te] > 0) & ~np.isnan(r_arr[te]) & ~np.isnan(x_arr[te])
            & ~np.isnan(r_hat) & ~np.isnan(x_hat)
        )
        mse_r = np.mean((r_hat[ok] - r_arr[te][ok]) ** 2)
        mse_x = np.mean((x_hat[ok] - x_arr[te][ok]) ** 2)

    metrics = {
        "seed": seed,
        "n_test": len(test_idx),
        "coverage": len(te) / len(test_idx),
        "accuracy": accuracy_score(y_true, y_pred),
        "mse_r": mse_r,
        "mse_x": mse_x,
    }

    return metrics, bias_cls, cm, test_idx, wald_width
# --------------------------------------------------
# Step 4: Monte Carlo loops for each test size
# --------------------------------------------------

seeds = range(BASE_SEED, BASE_SEED + N_SIMULATIONS)
metrics_by_size = {}
bias_by_size = {}
cm_by_size = {}
per_class_by_size = {}
lower_baseline_by_size = {}
upper_baseline_by_size = {}
wald_width_by_size = {}

for test_size in TEST_SIZES:
    print(f"\\nRunning {N_SIMULATIONS} simulations with TEST_SIZE={test_size:.0%}")
    results, bias_list = [], []
    lower_baseline_accuracies = []
    upper_baseline_accuracies = []
    wald_width_list = []
    cm_total = np.zeros((K, K))

    for seed in seeds:
        metrics, b_cls, cm, test_idx, wald_width = run_one_seed(seed, test_size)
        results.append(metrics)
        bias_list.append(b_cls)
        cm_total += cm
        wald_width_list.append(wald_width)

        # Lower reference: random independent guesses using global cable-type
        # frequencies, e.g. 354 / 1284 for a type occurring 354 times.
        baseline_rng = np.random.default_rng(seed + 2_000_000)
        random_predictions = baseline_rng.choice(
            K, size=len(test_idx), p=global_dist
        )
        lower_baseline_accuracies.append(
            accuracy_score(code[test_idx], random_predictions)
        )

        # Upper reference: hide labels from a fully synthetic Markov dataset
        # and reconstruct them with the same train/test procedure as the model.
        upper_metrics, _, _, _, _ = run_one_seed(
            seed,
            test_size,
            truth_code=synthetic_code,
            split_pool=all_idx,
            calculate_impedance=False,
        )
        upper_baseline_accuracies.append(upper_metrics["accuracy"])

    metrics_df = pd.DataFrame(results).set_index("seed")
    bias_df = pd.DataFrame(bias_list, index=list(seeds), columns=cable_types)

    metrics_by_size[test_size] = metrics_df
    bias_by_size[test_size] = bias_df
    cm_by_size[test_size] = cm_total
    lower_baseline_by_size[test_size] = np.asarray(lower_baseline_accuracies)
    upper_baseline_by_size[test_size] = np.asarray(upper_baseline_accuracies)
    wald_width_array = np.asarray(wald_width_list)
    valid_width_count = np.isfinite(wald_width_array).sum(axis=0)
    mean_wald_width = np.divide(
        np.nansum(wald_width_array, axis=0),
        valid_width_count,
        out=np.full((K, K), np.nan),
        where=valid_width_count > 0,
    )
    wald_width_by_size[test_size] = pd.DataFrame(
        mean_wald_width, index=cable_types, columns=cable_types
    )

    print(f"Ran {N_SIMULATIONS} simulations")
    print(f"Mean test-set size: {metrics_df['n_test'].mean():.1f}")
    evaluated_n = (metrics_df["n_test"] * metrics_df["coverage"]).round()
    print(f"Mean evaluated test segments: {evaluated_n.mean():.1f}")
    print(f"Mean coverage: {metrics_df['coverage'].mean():.1%}")
    print(
        f"Lower random baseline accuracy: "
        f"{np.mean(lower_baseline_accuracies):.2%} "
        f"(std {np.std(lower_baseline_accuracies, ddof=1):.2%})"
    )
    print(
        f"Upper synthetic Markov reference accuracy: "
        f"{np.mean(upper_baseline_accuracies):.2%} "
        f"(std {np.std(upper_baseline_accuracies, ddof=1):.2%})"
    )

    summary = pd.DataFrame({
        "mean": metrics_df.mean(),
        "std": metrics_df.std(ddof=1),
        "min": metrics_df.min(),
        "p2.5": metrics_df.quantile(0.025),
        "median": metrics_df.median(),
        "p97.5": metrics_df.quantile(0.975),
        "max": metrics_df.max(),
    })
    sample_count = metrics_df.count()
    critical_value = t.ppf(0.975, df=sample_count - 1)
    standard_error = summary["std"] / np.sqrt(sample_count)
    summary["ci95_lower"] = summary["mean"] - critical_value * standard_error
    summary["ci95_upper"] = summary["mean"] + critical_value * standard_error
    summary["ci95_mean_halfwidth"] = critical_value * standard_error
    pd.set_option("display.float_format", lambda v: f"{v:.6f}")
    pd.set_option("display.width", 200)

    print(f"\\n=== Summary for TEST_SIZE={test_size:.0%} ===")
    print(summary.loc[
        ["accuracy"],
        ["mean", "std", "ci95_lower", "ci95_upper"]
    ])
    print("\\n=== Impedance error ===")
    cols = ["mse_r", "mse_x"]
    print(summary.loc[
        cols, ["mean", "std", "ci95_lower", "ci95_upper"]
    ].to_string(float_format=lambda v: f"{v:.4e}"))

    # Average the per-split RMSE values and normalize by the fixed RMS reference.
    rmse_r = np.sqrt(metrics_df["mse_r"].dropna())
    rmse_x = np.sqrt(metrics_df["mse_x"].dropna())
    nrmse_r = (
        100 * rmse_r.mean() / r_reference_rms
        if np.isfinite(r_reference_rms) and r_reference_rms > 0 else np.nan
    )
    nrmse_x = (
        100 * rmse_x.mean() / x_reference_rms
        if np.isfinite(x_reference_rms) and x_reference_rms > 0 else np.nan
    )
    print(
        f"Resistance: RMSE={rmse_r.mean():.4e} +/- {rmse_r.std(ddof=1):.4e} ohm; "
        f"NRMSE={nrmse_r:.2f}%"
    )
    print(
        f"Reactance:  RMSE={rmse_x.mean():.4e} +/- {rmse_x.std(ddof=1):.4e} ohm; "
        f"NRMSE={nrmse_x:.2f}%"
    )
    print(
        f"Reference RMS: resistance={r_reference_rms:.4g} ohm, "
        f"reactance={x_reference_rms:.4g} ohm"
    )

    per_class_by_size[test_size] = pd.DataFrame({
        "bias_mean": bias_df.mean(),
        "bias_std": bias_df.std(ddof=1),
        "total_test_support": cm_total.sum(axis=1).astype(int),
    })
    print(f"\\n=== Per cable type for TEST_SIZE={test_size:.0%} ===")
    print(per_class_by_size[test_size].sort_values(
        "total_test_support", ascending=False
    ))


# --------------------------------------------------
# Step 6: Visualisation
# --------------------------------------------------

COLORS = {0.65: "#0072B2", 0.40: "#D55E00", 0.15: "#009E73"}
LABELS = {size: f"TEST_SIZE={size:.0%}" for size in TEST_SIZES}


def plot_histograms(values_by_size, title, xlabel, bins=50):
    """Plot test-size distributions with common histogram bin edges."""
    finite_values = [v[np.isfinite(v)] for v in values_by_size.values()
                     if np.isfinite(v).any()]
    if not finite_values:
        return
    histogram_values = np.concatenate(finite_values)
    bin_edges = np.histogram_bin_edges(histogram_values, bins=bins)

    fig, ax = plt.subplots(figsize=(13, 6))
    for size, raw_values in values_by_size.items():
        values = np.asarray(raw_values, dtype=float)
        values = values[np.isfinite(values)]
        if len(values) == 0:
            continue
        color = COLORS[size]
        mean = values.mean()
        ax.hist(values, bins=bin_edges, color=color, alpha=0.28,
                edgecolor=color, label=f"{LABELS[size]} (mean={mean:.4g})")
        ax.axvline(mean, color=color, linestyle="--", linewidth=1.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of seeds")
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    plt.show()


# 6.1: Model accuracy across seeds
plot_histograms(
    {
        size: metrics_by_size[size]["accuracy"].to_numpy(dtype=float)
        for size in TEST_SIZES
    },
    f"Cable type accuracy across {N_SIMULATIONS} random splits",
    "Accuracy", bins=50,
)

# 6.2: Lower random baseline across seeds
plot_histograms(
    lower_baseline_by_size,
    f"Lower random baseline across {N_SIMULATIONS} random splits",
    "Accuracy", bins=50,
)

# 6.3: Synthetic Markov reference across seeds
plot_histograms(
    upper_baseline_by_size,
    f"Synthetic Markov reference across {N_SIMULATIONS} random splits",
    "Accuracy", bins=50,
)

# 6.4: Bias per cable type (predicted share - actual share)
actual_type_counts = np.bincount(code[known_idx], minlength=K)
class_order = sorted(
    cable_types,
    key=lambda t: actual_type_counts[type_pos[t]],
    reverse=True,
)
y_positions = np.arange(K)
offsets = np.linspace(-0.22, 0.22, len(TEST_SIZES))
fig, ax = plt.subplots(figsize=(12, max(7, K * 0.45)))
for size_i, size in enumerate(TEST_SIZES):
    pc = per_class_by_size[size].reindex(class_order)
    ax.errorbar(pc["bias_mean"], y_positions + offsets[size_i],
                xerr=pc["bias_std"].fillna(0), fmt="o", capsize=3,
                color=COLORS[size], label=LABELS[size])
ax.axvline(0, color="black", linewidth=0.8)
ax.set_yticks(y_positions, [
    f"{t} (n={actual_type_counts[type_pos[t]]})" for t in class_order
])
ax.invert_yaxis()
ax.set_xlabel("Bias (predicted share - actual share)")
ax.set_ylabel("Cable type")
ax.set_title("Bias per cable type across test sizes")
ax.legend()
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.show()

# 6.5: Show each confusion matrix in its own figure
matrix_indices = [type_pos[t] for t in class_order]
matrix_y_labels = [
    f"({i}) {t} (n={actual_type_counts[type_pos[t]]})"
    for i, t in enumerate(class_order, start=1)
]
matrix_x_labels = [
    f"({i})" for i in range(1, K + 1)
]
for size in TEST_SIZES:
    cm_total = cm_by_size[size]
    cm_total = cm_total[np.ix_(matrix_indices, matrix_indices)]
    row_sums = cm_total.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_total, row_sums, out=np.zeros_like(cm_total),
                        where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(max(10, K * 0.8), max(8, K * 0.65)))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            if cm_norm[i, j] >= 0.05:
                ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center",
                        va="center", fontsize=8)
    ax.set_xticks(range(K), matrix_x_labels, rotation=45, ha="right")
    ax.set_yticks(range(K), matrix_y_labels)
    ax.set_xlabel("Predicted cable type")
    ax.set_ylabel("Actual cable type")
    ax.set_title(f"Confusion matrix, {LABELS[size]} (all seeds, row-normalised)")
    fig.colorbar(im, ax=ax, label="Share of actual type")
    plt.tight_layout()
    plt.show()


# 6.6: Mean width of 95% Wald confidence intervals for Markov probabilities
ci_class_order = class_order.copy()

# Manual ordering requested for the confidence-interval matrix only:
# swap (20) with (22), then swap (21) with the new (22).
ci_class_order[19], ci_class_order[21] = (
    ci_class_order[21], ci_class_order[19]
)
ci_class_order[20], ci_class_order[21] = (
    ci_class_order[21], ci_class_order[20]
)
ci_y_labels = [
    f"({i}) {t} (n={actual_type_counts[type_pos[t]]})"
    for i, t in enumerate(ci_class_order, start=1)
]

for size in TEST_SIZES:
    ordered_width = wald_width_by_size[size].reindex(
        index=ci_class_order, columns=ci_class_order
    )

    fig, ax = plt.subplots(figsize=(max(10, K * 0.8), max(8, K * 0.65)))
    im = ax.imshow(
        ordered_width.to_numpy(),
        cmap="viridis",
        aspect="auto",
        interpolation="nearest",
    )
    ax.set_xticks(np.arange(K), matrix_x_labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(K), ci_y_labels)
    ax.set_xlabel("Next cable type")
    ax.set_ylabel("Previous cable type")
    ax.set_title(
        f"Mean width of 95% Wald confidence intervals, {LABELS[size]}"
    )
    fig.colorbar(im, ax=ax, label="Mean confidence interval width")
    plt.tight_layout()
    plt.show()


# 6.7: MSE for resistance and reactance
plot_histograms(
    {
        size: metrics_by_size[size]["mse_r"].to_numpy(dtype=float)
        for size in TEST_SIZES
    },
    "MSE of resistance across seeds",
    "MSE resistance (ohm^2)", bins=50,
)
plot_histograms(
    {
        size: metrics_by_size[size]["mse_x"].to_numpy(dtype=float)
        for size in TEST_SIZES
    },
    "MSE of reactance across seeds",
    "MSE reactance (ohm^2)", bins=50,
)
