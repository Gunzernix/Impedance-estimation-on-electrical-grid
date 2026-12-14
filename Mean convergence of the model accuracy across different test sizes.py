#Mean convergence of the model accuracy across different test sizes
# accuracy_vs_test_size.py
# ==================================================
# Mean cable-type accuracy as a function of test size
# ==================================================

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# Settings
# --------------------------------------------------

TEST_SIZES = np.arange(1, 100, dtype=float) / 100  # 1% through 99%
N_SIMULATIONS = 1000
BASE_SEED = 0
USE_FALLBACK = True

invalid_labels = {"asset", "unknown", "not available"}


# --------------------------------------------------
# Load the same 100 topologies as the main script
# --------------------------------------------------

base_path = Path("100topologier")
if not base_path.is_dir():
    raise FileNotFoundError(
        f"Could not find '{base_path}'. Run this script from the project folder "
        "that contains the 100topologier directory."
    )

grid_folders = sorted(
    folder for folder in base_path.iterdir()
    if folder.is_dir()
    and (folder / "segments.csv").exists()
    and (folder / "edges.csv").exists()
    and (folder / "nodes.csv").exists()
)
if not grid_folders:
    raise FileNotFoundError(
        f"No complete topologies with segments.csv, edges.csv, and nodes.csv "
        f"were found in '{base_path}'."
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
# Known cable labels and integer codes (-1 means unknown)
# --------------------------------------------------

unknown_mask = (
    all_segments["type_description_raw"].isna()
    | all_segments["type_description_raw"]
        .astype(str).str.strip().str.lower().isin(invalid_labels)
    | (all_segments["description_status"] == "unknown")
)

n_total = len(all_segments)
known_idx = np.where(~unknown_mask.to_numpy())[0]
cable_types = sorted(
    all_segments.loc[~unknown_mask, "type_description_raw"].unique()
)
K = len(cable_types)
type_pos = {cable_type: i for i, cable_type in enumerate(cable_types)}

code = (
    all_segments["type_description_raw"].map(type_pos)
    .where(~unknown_mask, -1)
    .fillna(-1)
    .astype(int)
    .to_numpy()
)

print(f"Total segments: {n_total}")
print(f"Known cable labels available for splitting: {len(known_idx)}")
print(f"Number of cable types: {K}")


# --------------------------------------------------
# Build the same root-directed segment order as the main script
# --------------------------------------------------

if all_segments.duplicated(["grid_id", "edge_id", "position"]).any():
    raise ValueError("Segment identifiers are not unique.")

index_by_key = {
    key: i for i, key in enumerate(
        zip(
            all_segments["grid_id"],
            all_segments["edge_id"],
            all_segments["position"],
        )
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
                "grid_id": grid_id,
                "edge_id": edge_id,
                "parent_node": current,
                "child_node": nxt,
            })

    if len(visited) != len(nodes):
        raise ValueError(f"Topology {grid_id} is not fully connected.")

    for edge in edges.itertuples():
        edge_segments = segments[segments["edge_id"] == edge.edge_id]
        edge_sequences[(grid_id, edge.edge_id)] = edge_segments.sort_values("position")

directed_edges = pd.DataFrame(directed_edges)

for edge in directed_edges.itertuples():
    key = (edge.grid_id, edge.edge_id)
    original_edge = all_edges[
        (all_edges["grid_id"] == edge.grid_id)
        & (all_edges["edge_id"] == edge.edge_id)
    ].iloc[0]
    if edge.parent_node == original_edge["to_node"]:
        edge_sequences[key] = edge_sequences[key].sort_values(
            "position", ascending=False
        )

incoming_edge = {
    (row.grid_id, row.child_node): row.edge_id
    for row in directed_edges.itertuples()
}

order, prev = [], []
for edge in directed_edges.itertuples():
    grid_id, edge_id = edge.grid_id, edge.edge_id
    positions = edge_sequences[(grid_id, edge_id)]["position"].tolist()

    parent_last = -1
    parent_edge_id = incoming_edge.get((grid_id, edge.parent_node))
    if parent_edge_id is not None:
        parent_seq = edge_sequences[(grid_id, parent_edge_id)]
        if len(parent_seq) > 0:
            parent_last = index_by_key[
                (grid_id, parent_edge_id, parent_seq["position"].iloc[-1])
            ]

    for i, position in enumerate(positions):
        order.append(index_by_key[(grid_id, edge_id, position)])
        prev.append(
            index_by_key[(grid_id, edge_id, positions[i - 1])]
            if i > 0 else parent_last
        )

order = np.asarray(order, dtype=int)
prev = np.asarray(prev, dtype=int)
if len(order) != n_total:
    raise ValueError(f"Processing order contains {len(order)} of {n_total} segments.")

has_prev = prev >= 0
prev_safe = np.where(has_prev, prev, 0)


# --------------------------------------------------
# One accuracy simulation
# --------------------------------------------------

def run_one_accuracy(seed, test_size):
    train_idx, test_idx = train_test_split(
        known_idx,
        test_size=test_size,
        random_state=seed,
        shuffle=True,
    )

    is_train = np.zeros(n_total, dtype=bool)
    is_train[train_idx] = True

    # Estimate P(next cable | previous cable) from training transitions only.
    train_transition_mask = (
        has_prev
        & is_train[order]
        & is_train[prev_safe]
    )
    counts = np.zeros((K, K), dtype=float)
    np.add.at(
        counts,
        (code[prev[train_transition_mask]], code[order[train_transition_mask]]),
        1,
    )

    row_totals = counts.sum(axis=1, keepdims=True)
    probabilities = np.divide(
        counts,
        row_totals,
        out=np.full_like(counts, np.nan),
        where=row_totals > 0,
    )
    row_has_data = ~np.isnan(probabilities).all(axis=1)
    probabilities = np.nan_to_num(probabilities)

    # Fallback distribution used for roots and rows without transitions.
    train_distribution = (
        np.bincount(code[train_idx], minlength=K) / len(train_idx)
    )

    resolved = np.where(is_train, code, -1)
    predicted = np.full(n_total, -1, dtype=int)
    prediction_rng = np.random.default_rng(seed + 1_000_000)

    # Only visit hidden labels; revealed training labels remain in `resolved`.
    hidden = ~is_train[order]
    for current, previous in zip(order[hidden], prev[hidden]):
        previous_type = resolved[previous] if previous >= 0 else -1

        if previous_type >= 0 and row_has_data[previous_type]:
            p = probabilities[previous_type]
        elif USE_FALLBACK:
            p = train_distribution
        else:
            continue

        guess = int(prediction_rng.choice(K, p=p))
        resolved[current] = guess
        predicted[current] = guess

    # Accuracy is measured only on held-out labels that were reconstructed.
    evaluated = test_idx[predicted[test_idx] >= 0]
    if len(evaluated) == 0:
        return np.nan, len(test_idx), 0

    accuracy = np.mean(predicted[evaluated] == code[evaluated])
    return accuracy, len(test_idx), len(evaluated)


# --------------------------------------------------
# Sweep 1% to 99% test size, with 1000 random splits each
# --------------------------------------------------

seeds = range(BASE_SEED, BASE_SEED + N_SIMULATIONS)
mean_accuracy = []
ci_lower = []
ci_upper = []
mean_test_count = []
mean_evaluated_count = []

for size_index, test_size in enumerate(TEST_SIZES, start=1):
    accuracies = np.empty(N_SIMULATIONS, dtype=float)
    test_counts = np.empty(N_SIMULATIONS, dtype=float)
    evaluated_counts = np.empty(N_SIMULATIONS, dtype=float)

    for simulation_index, seed in enumerate(seeds):
        accuracy, test_count, evaluated_count = run_one_accuracy(seed, test_size)
        accuracies[simulation_index] = accuracy
        test_counts[simulation_index] = test_count
        evaluated_counts[simulation_index] = evaluated_count

    valid_accuracy = accuracies[np.isfinite(accuracies)]
    n_valid = len(valid_accuracy)
    mean = np.mean(valid_accuracy)
    standard_error = np.std(valid_accuracy, ddof=1) / np.sqrt(n_valid)
    margin = t.ppf(0.975, df=n_valid - 1) * standard_error

    mean_accuracy.append(mean)
    ci_lower.append(mean - margin)
    ci_upper.append(mean + margin)
    mean_test_count.append(np.mean(test_counts))
    mean_evaluated_count.append(np.mean(evaluated_counts))

    print(
        f"[{size_index:02d}/{len(TEST_SIZES)}] "
        f"TEST_SIZE={test_size:.0%}: mean accuracy={mean:.4f}, "
        f"95% CI=({mean - margin:.4f}, {mean + margin:.4f}), "
        f"mean test cables={np.mean(test_counts):.1f}"
    )

results = pd.DataFrame({
    "test_size": TEST_SIZES,
    "mean_accuracy": mean_accuracy,
    "ci95_lower": ci_lower,
    "ci95_upper": ci_upper,
    "mean_test_cables": mean_test_count,
    "mean_evaluated_cables": mean_evaluated_count,
})


# --------------------------------------------------
# Plot the mean accuracy curve
# --------------------------------------------------

x = results["test_size"].to_numpy() * 100
y = results["mean_accuracy"].to_numpy() * 100
y_lower = results["ci95_lower"].to_numpy() * 100
y_upper = results["ci95_upper"].to_numpy() * 100

fig, ax = plt.subplots(figsize=(11, 6))
ax.plot(x, y, color="#0072B2", marker="o", markersize=3, linewidth=1.8,
        label="Mean accuracy")
ax.fill_between(x, y_lower, y_upper, color="#0072B2", alpha=0.18,
                label="95% CI for mean")
ax.set_xlim(1, 99)
ax.set_xlabel("Test size (% of known cable labels held out)")
ax.set_ylabel("Mean accuracy (%)")
ax.set_title(f"Mean cable-type accuracy across {N_SIMULATIONS} splits per test size")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
plt.show()
