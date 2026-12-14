#02_On_Dataset.py
# ==================================================
# Cable type reconstruction - application to full dataset
# ==================================================
# Estimates the transition model P(C_i | C_{i-1}) from all known segments,
# applies it to unknown segments (most likely type via idxmax),
# estimates their impedances, and visualises the reconstructed topology.

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# --------------------------------------------------
# Settings
# --------------------------------------------------

# Labels that are NOT real cable types (compared in lower case)
invalid_labels = {"asset", "unknown", "not available"}

# True : segments without a usable predecessor get the most common known type
# False: such segments are left unreconstructed
USE_FALLBACK = True


def is_invalid(t):
    """True if a cable type label is missing or not a real cable type."""
    return pd.isna(t) or str(t).strip().lower() in invalid_labels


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
# Step 1.1: Separate known and unknown cable types
# --------------------------------------------------
# "Unknown" is defined ONCE; "known" is its complement,
# so the two groups can never overlap.

unknown_mask = (
    all_segments["type_description_raw"].isna()
    | all_segments["type_description_raw"]
        .astype(str).str.strip().str.lower().isin(invalid_labels)
    | (all_segments["description_status"] == "unknown")
)

known_segments = all_segments[~unknown_mask].copy()
unknown_segments = all_segments[unknown_mask].copy()

print(f"\nTotal segments:   {len(all_segments)}")
print(f"Known segments:   {len(known_segments)}")
print(f"Unknown segments: {len(unknown_segments)}")

print("\nCable type distribution (known):")
print(known_segments["type_description_raw"].value_counts())


# --------------------------------------------------
# Step 1.2: Per-metre r, x, z for each known cable type
# --------------------------------------------------

valid = known_segments[
    (known_segments["length_m"] > 0)
    & (known_segments["r_raw"] > 0)
    & (known_segments["x_raw"] > 0)
].copy()

valid["r_constant"] = valid["r_raw"] / valid["length_m"]
valid["x_constant"] = valid["x_raw"] / valid["length_m"]

cable_constants = (
    valid.groupby("type_description_raw")
    .agg(
        r_constant=("r_constant", "mean"),
        x_constant=("x_constant", "mean"),
        n_segments=("r_constant", "size"),
    )
)

# Complex impedance per metre from the mean r and x
cable_constants["z_constant"] = (
    cable_constants["r_constant"] + 1j * cable_constants["x_constant"]
)

pd.set_option("display.float_format", lambda v: f"{v:.8f}")
print(cable_constants)


# --------------------------------------------------
# Step 2: Estimate the transition model from known segments
# --------------------------------------------------

# Step 2.1: Order segments and direct edges away from the root
# --------------------------------------------------

segment_key = ["grid_id", "edge_id", "position"]

if all_segments.duplicated(segment_key).any():
    raise ValueError("Segment identifiers are not unique.")

# Known cable type for every known segment
training_types = {
    (row.grid_id, row.edge_id, row.position): row.type_description_raw
    for row in known_segments.itertuples()
}

edge_sequences = {}   # ordered segments per edge
directed_edges = []   # edges oriented away from the root (BFS order)

for grid_id in all_edges["grid_id"].unique():

    edges = all_edges[all_edges["grid_id"] == grid_id].copy()
    nodes = all_nodes[all_nodes["grid_id"] == grid_id].copy()
    segments = all_segments[all_segments["grid_id"] == grid_id].copy()

    root_nodes = nodes[nodes["is_root"] == True]["node_id"].tolist()
    if len(root_nodes) != 1:
        raise ValueError(f"Topology {grid_id} has {len(root_nodes)} root nodes.")
    root = root_nodes[0]

    # Undirected adjacency list
    adjacency = {}
    for edge in edges.itertuples():
        adjacency.setdefault(edge.from_node, []).append((edge.to_node, edge.edge_id))
        adjacency.setdefault(edge.to_node, []).append((edge.from_node, edge.edge_id))

    # BFS from the root
    visited_nodes = {root}
    queue = [root]

    while queue:
        current_node = queue.pop(0)
        for next_node, edge_id in adjacency.get(current_node, []):
            if next_node in visited_nodes:
                continue
            visited_nodes.add(next_node)
            queue.append(next_node)
            directed_edges.append({
                "grid_id": grid_id,
                "edge_id": edge_id,
                "parent_node": current_node,
                "child_node": next_node,
            })

    if len(visited_nodes) != len(nodes):
        raise ValueError(f"Topology {grid_id} is not fully connected.")

    # Segments ordered by position (from_node -> to_node)
    for edge in edges.itertuples():
        edge_segments = segments[segments["edge_id"] == edge.edge_id].copy()
        edge_sequences[(grid_id, edge.edge_id)] = edge_segments.sort_values("position")

directed_edges = pd.DataFrame(directed_edges)

# Reverse the segment order when the edge points against the root direction
for edge in directed_edges.itertuples():
    key = (edge.grid_id, edge.edge_id)
    sequence = edge_sequences[key]

    original_edge = all_edges[
        (all_edges["grid_id"] == edge.grid_id)
        & (all_edges["edge_id"] == edge.edge_id)
    ].iloc[0]

    if edge.parent_node == original_edge["to_node"]:
        sequence = sequence.sort_values("position", ascending=False)

    edge_sequences[key] = sequence


# Step 2.2: Find transitions between consecutive known segments
# --------------------------------------------------

# Node -> edge entering that node
incoming_edge = {
    (row.grid_id, row.child_node): row.edge_id
    for row in directed_edges.itertuples()
}

transitions = []

for edge in directed_edges.itertuples():

    grid_id = edge.grid_id
    edge_id = edge.edge_id
    current_sequence = edge_sequences[(grid_id, edge_id)]

    # 1. Transitions within the same edge
    keys = [(grid_id, edge_id, row.position) for row in current_sequence.itertuples()]

    for previous_key, current_key in zip(keys[:-1], keys[1:]):
        if previous_key in training_types and current_key in training_types:
            transitions.append({
                "previous_type": training_types[previous_key],
                "current_type": training_types[current_key],
            })

    # 2. Transition from the incoming edge into this edge
    parent_edge_id = incoming_edge.get((grid_id, edge.parent_node))

    if parent_edge_id is not None:
        previous_sequence = edge_sequences[(grid_id, parent_edge_id)]

        if len(previous_sequence) > 0 and len(current_sequence) > 0:
            previous_key = (grid_id, parent_edge_id, previous_sequence.iloc[-1]["position"])
            current_key = (grid_id, edge_id, current_sequence.iloc[0]["position"])

            if previous_key in training_types and current_key in training_types:
                transitions.append({
                    "previous_type": training_types[previous_key],
                    "current_type": training_types[current_key],
                })

transitions = pd.DataFrame(transitions)

print(f"\nNumber of observed transitions: {len(transitions)}")
print(transitions.head())


# Step 2.3: Count transitions
# --------------------------------------------------

cable_types = sorted(known_segments["type_description_raw"].dropna().unique())

transition_counts = pd.crosstab(
    transitions["previous_type"],
    transitions["current_type"],
).reindex(index=cable_types, columns=cable_types, fill_value=0)

# Overall distribution of known cable types (used as fallback)
cable_distribution = (
    known_segments["type_description_raw"]
    .value_counts(normalize=True)
    .reindex(cable_types, fill_value=0)
)

print("\nOverall cable type distribution:")
print(cable_distribution)


# Step 2.4: Maximum likelihood estimate of P(C_i | C_{i-1})
# --------------------------------------------------

row_totals = transition_counts.sum(axis=1)

transition_probabilities = transition_counts.div(
    row_totals.replace(0, np.nan),
    axis=0,
)

print("\nEstimated transition probabilities:")
print(transition_probabilities.round(3))


# --------------------------------------------------
# Step 3: Identify the previous segment of every segment
# --------------------------------------------------

previous_segment = {}

for edge in directed_edges.itertuples():

    grid_id = edge.grid_id
    edge_id = edge.edge_id

    current_sequence = edge_sequences[(grid_id, edge_id)]
    rows = list(current_sequence.itertuples())
    parent_edge_id = incoming_edge.get((grid_id, edge.parent_node))

    for i, row in enumerate(rows):

        current_key = (grid_id, edge_id, row.position)

        if i > 0:
            # Previous segment is on the same edge
            previous_segment[current_key] = (grid_id, edge_id, rows[i - 1].position)

        elif parent_edge_id is not None:
            # Previous segment is the last one on the incoming edge
            parent_sequence = edge_sequences[(grid_id, parent_edge_id)]

            if len(parent_sequence) > 0:
                previous_segment[current_key] = (
                    grid_id, parent_edge_id, parent_sequence.iloc[-1]["position"]
                )


# --------------------------------------------------
# Step 4: Apply the model to unknown cable types
# --------------------------------------------------

# Step 4.1: Prepare lookups and result columns
# --------------------------------------------------

index_by_key = {
    (row.grid_id, row.edge_id, row.position): idx
    for idx, row in zip(all_segments.index, all_segments.itertuples())
}

unknown_by_key = {
    (row.grid_id, row.edge_id, row.position): is_unknown
    for row, is_unknown in zip(all_segments.itertuples(), unknown_mask)
}

actual_type_by_key = {
    (row.grid_id, row.edge_id, row.position): row.type_description_raw
    for row in all_segments.itertuples()
}

all_segments["predicted_type"] = None
all_segments["previous_type"] = None
all_segments["confidence"] = np.nan

# Known types are retained; unknown types are filled in below
all_segments["reconstructed_type"] = np.where(
    unknown_mask, None, all_segments["type_description_raw"]
)

probability_results_unknown = pd.DataFrame(
    np.nan, index=all_segments.index, columns=cable_types
)

# Most common known type, used when no transition data is available
fallback_type = cable_distribution.idxmax()

# Step 4.2: Reconstruct unknown cable types by sampling from probabilities

# Use a fixed seed so the random reconstruction is reproducible.
prediction_rng = np.random.default_rng(42)

# Store the known or reconstructed type of each segment.
resolved_types = {}

for edge in directed_edges.itertuples():

    grid_id = edge.grid_id
    edge_id = edge.edge_id
    current_sequence = edge_sequences[(grid_id, edge_id)]

    for row in current_sequence.itertuples():

        current_key = (grid_id, edge_id, row.position)
        current_idx = index_by_key[current_key]

        # Known segment: keep its actual type.
        if not unknown_by_key[current_key]:
            resolved_types[current_key] = actual_type_by_key[current_key]
            continue

        # Find the type of the preceding segment, if it exists.
        previous_key = previous_segment.get(current_key)
        previous_type_value = (
            resolved_types.get(previous_key)
            if previous_key is not None
            else None
        )

        # Get the Markov probabilities for the previous type.
        probabilities = None

        if (
            previous_type_value is not None
            and previous_type_value in transition_probabilities.index
        ):
            transition_row = transition_probabilities.loc[previous_type_value]

            if transition_row.notna().any():
                probabilities = transition_row.fillna(0)

        # If no usable Markov row exists, use the overall known-type distribution.
        if probabilities is None:
            if not USE_FALLBACK:
                continue

            probabilities = cable_distribution

        # Ensure the probabilities sum to 1.
        probability_values = probabilities.to_numpy(dtype=float)
        probability_values /= probability_values.sum()

        # Randomly draw a type according to the Markov probabilities.
        predicted_type = prediction_rng.choice(
            probabilities.index.to_numpy(),
            p=probability_values,
        )

        # Confidence is the probability assigned to the type that was drawn.
        confidence = float(probabilities.loc[predicted_type])

        all_segments.at[current_idx, "previous_type"] = previous_type_value
        all_segments.at[current_idx, "predicted_type"] = predicted_type
        all_segments.at[current_idx, "reconstructed_type"] = predicted_type
        all_segments.at[current_idx, "confidence"] = confidence

        probability_results_unknown.loc[current_idx] = probabilities

        # The sampled type becomes the predecessor for later segments.
        resolved_types[current_key] = predicted_type

# Step 4.3: Estimated impedance from datasheet constants and lengths
# --------------------------------------------------

for name in ["r", "x", "z"]:
    all_segments[f"{name}_constant_estimated"] = (
        all_segments["reconstructed_type"].map(cable_constants[f"{name}_constant"])
    )
    all_segments[f"{name}_estimated"] = (
        all_segments[f"{name}_constant_estimated"] * all_segments["length_m"]
    )

unknown_results = all_segments.loc[unknown_mask].copy()

print("\nEstimated impedance:")
print(
    unknown_results[
        ["grid_id", "edge_id", "position", "length_m",
         "predicted_type", "r_estimated", "x_estimated", "z_estimated"]
    ].head(20)
)


# --------------------------------------------------
# Step 5: Visualise full-dataset reconstruction
# --------------------------------------------------

# Step 5.1: Distribution of known, estimated, and overall cable types

known_counts = known_segments["type_description_raw"].value_counts()

estimated_types = unknown_results.dropna(subset=["predicted_type"])
estimated_counts = estimated_types["predicted_type"].value_counts()

all_types = sorted(set(known_counts.index) | set(estimated_counts.index))

comparison = pd.DataFrame({
    "Known": known_counts.reindex(all_types, fill_value=0),
    "Estimated": estimated_counts.reindex(all_types, fill_value=0),
})

comparison["Overall"] = comparison["Known"] + comparison["Estimated"]

# Most frequent known cable type first
comparison = comparison.sort_values(
    "Known",
    ascending=False,
    kind="stable",
)

# Normalize each group separately to percentages
comparison_percentage = comparison.div(
    comparison.sum(axis=0),
    axis=1,
) * 100

comparison_percentage.plot(kind="bar", figsize=(13, 6), width=0.8)
plt.xlabel("Cable type")
plt.ylabel("Percentage (%)")
plt.title("Distribution of known, estimated, and combined cable types")
plt.legend(title="Segment group")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()


total_unknown = len(unknown_results)
reconstructed_count = len(estimated_types)
not_reconstructed_count = total_unknown - reconstructed_count
coverage = reconstructed_count / total_unknown * 100

print(f"Total unknown segments: {total_unknown}")
print(f"Reconstructed segments: {reconstructed_count}")
print(f"Not reconstructed: {not_reconstructed_count}")
print(f"Reconstruction coverage: {coverage:.2f}%")

# Inspect segments that were not reconstructed
not_reconstructed = unknown_results[unknown_results["predicted_type"].isna()].copy()

print(
    not_reconstructed[
        ["grid_id", "edge_id", "position",
         "type_description_raw", "description_status", "previous_type"]
    ].head(20)
)

not_reconstructed["previous_key"] = [
    previous_segment.get((row.grid_id, row.edge_id, row.position))
    for row in not_reconstructed.itertuples()
]

print("\nFordeling efter position:")
print(not_reconstructed["position"].value_counts().sort_index())

print("\nHar en forgænger i previous_segment:")
print(not_reconstructed["previous_key"].notna().value_counts())


# Step 5.2: Heatmap of transition probabilities

# Sort by frequency in the known data, most frequent first
cable_type_counts = known_segments["type_description_raw"].value_counts()
cable_order = cable_type_counts.index.tolist()

# Reorder a copy for plotting only
probability_matrix_plot = transition_probabilities.reindex(
    index=cable_order,
    columns=cable_order,
)

y_labels = [
    f"({i}) {cable_type} (n={cable_type_counts[cable_type]})"
    for i, cable_type in enumerate(cable_order, start=1)
]
x_labels = [f"({i})" for i in range(1, len(cable_order) + 1)]

fig, ax = plt.subplots(figsize=(14, 10))

im = ax.imshow(
    probability_matrix_plot,
    cmap="Blues",
    vmin=0,
    vmax=1,
    aspect="auto",
)

for i in range(probability_matrix_plot.shape[0]):
    for j in range(probability_matrix_plot.shape[1]):
        value = probability_matrix_plot.iloc[i, j]
        label = f"{value:.2f}" if pd.notna(value) else ""
        ax.text(j, i, label, ha="center", va="center", fontsize=9)

ax.set_xticks(range(len(cable_order)))
ax.set_yticks(range(len(cable_order)))
ax.set_xticklabels(x_labels, rotation=45, ha="right")
ax.set_yticklabels(y_labels)

ax.set_xlabel("Current cable type")
ax.set_ylabel("Previous cable type")
ax.set_title(r"$P(C_i \mid C_{i-1})$")

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Probability")

plt.tight_layout()
plt.show()


# Step 5.3: Topology plot before / after reconstruction
# --------------------------------------------------

# 5.3.1: Select topology
grid_id = "3715"

grid_nodes = all_nodes[all_nodes["grid_id"] == grid_id].copy()
grid_edges = all_edges[all_edges["grid_id"] == grid_id].copy()
grid_segments = all_segments[all_segments["grid_id"] == grid_id].copy()

# 5.3.2: Build graph
G = nx.Graph()

for row in grid_nodes.itertuples():
    G.add_node(row.node_id, node_kind=row.node_kind, is_root=row.is_root)

for row in grid_edges.itertuples():
    G.add_edge(row.from_node, row.to_node, edge_id=row.edge_id)

# 5.3.3: Hierarchical positions
root_node = grid_nodes.loc[grid_nodes["is_root"] == 1, "node_id"].iloc[0]

depths = nx.single_source_shortest_path_length(G, root_node)

levels = {}
for node, depth in depths.items():
    levels.setdefault(depth, []).append(node)

pos = {}
for depth, nodes_at_depth in levels.items():
    nodes_at_depth = sorted(nodes_at_depth)
    x_positions = np.linspace(-1, 1, len(nodes_at_depth))
    for node, x in zip(nodes_at_depth, x_positions):
        pos[node] = (x, -depth)

# 5.3.4: Colours for real cable types only
plot_types = sorted(
    t for t in grid_segments["type_description_raw"].dropna().unique()
    if not is_invalid(t)
)

# Include reconstructed types so they also get a colour and a legend entry
plot_types = sorted(
    set(plot_types)
    | {t for t in grid_segments["reconstructed_type"].dropna().unique()
       if not is_invalid(t)}
)

colors = plt.cm.nipy_spectral(np.linspace(0, 1, max(len(plot_types), 1)))
type_colors = dict(zip(plot_types, colors))

unknown_color = "pink"
root_color = "red"


# 5.3.5: Plot function
def plot_topology(state):

    fig, ax = plt.subplots(figsize=(18, 12))

    for edge in grid_edges.itertuples():

        x1, y1 = pos[edge.from_node]
        x2, y2 = pos[edge.to_node]

        edge_segments = (
            grid_segments[grid_segments["edge_id"] == edge.edge_id]
            .sort_values("position")
        )

        if edge_segments.empty:
            ax.plot([x1, x2], [y1, y2], color=unknown_color, linewidth=2)
            continue

        lengths = edge_segments["length_m"].to_numpy(dtype=float)

        if (
            not np.all(np.isfinite(lengths))
            or np.any(lengths <= 0)
            or lengths.sum() <= 0
        ):
            lengths = np.ones(len(edge_segments))

        proportions = lengths / lengths.sum()
        start = 0

        for (_, segment), proportion in zip(edge_segments.iterrows(), proportions):

            end = start + proportion

            xa = x1 + start * (x2 - x1)
            ya = y1 + start * (y2 - y1)
            xb = x1 + end * (x2 - x1)
            yb = y1 + end * (y2 - y1)

            if state == "before":
                cable_type = segment["type_description_raw"]
            else:
                cable_type = segment["reconstructed_type"]

            if is_invalid(cable_type):
                color = unknown_color
            else:
                color = type_colors.get(cable_type, unknown_color)

            ax.plot(
                [xa, xb], [ya, yb],
                color=color, linewidth=2.5, solid_capstyle="butt"
            )

            start = end

    # Nodes
    node_markers = {"consumer_group": "o", "junction_box": "s", "substation": "^"}

    for node_kind, marker in node_markers.items():
        node_ids = grid_nodes.loc[
            (grid_nodes["node_kind"] == node_kind)
            & (grid_nodes["node_id"] != root_node),
            "node_id",
        ]
        if len(node_ids) > 0:
            nx.draw_networkx_nodes(
                G, pos,
                nodelist=node_ids.tolist(),
                node_color="dimgray",
                node_size=20,
                node_shape=marker,
                ax=ax,
            )

    nx.draw_networkx_nodes(
        G, pos,
        nodelist=[root_node],
        node_color=root_color,
        node_size=130,
        node_shape="s",
        ax=ax,
    )

    nx.draw_networkx_labels(G, pos, font_size=6, ax=ax)

    # Legend
    legend_elements = [Patch(facecolor=type_colors[t], label=t) for t in plot_types]
    legend_elements.extend([
        Patch(facecolor=unknown_color, label="Unknown"),
        Line2D([0], [0], marker="s", color="w",
               markerfacecolor=root_color, markersize=10, label="Root node"),
    ])

    ax.legend(
        handles=legend_elements,
        title="Cable types",
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
    )

    title = "Before reconstruction" if state == "before" else "After reconstruction"
    ax.set_title(f"Grid {grid_id} - {title}")
    ax.axis("off")

    plt.tight_layout()


# 5.3.6: Plot before and after
plot_topology("before")
plot_topology("after")
plt.show()