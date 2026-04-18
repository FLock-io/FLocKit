"""
data_utils.py - Graph data loading and preprocessing for FedGCN.

Loads node-classification datasets from per-client files and prepares them
for the FedGCN training loop: symmetric adjacency normalisation
(``D^(-1/2) A D^(-1/2)``), random train/val/test mask generation, and
support for both the Cora text format and ``.pkl/.npz/.json`` payloads.

Key Functions:
    normalize_adjacency_matrix    - Symmetric normalisation with self-loops.
    split_graph_data              - Random train/val/test mask generation.
    load_cora_format_dataset      - Load ``cora.content`` + ``cora.cites``.
    load_standard_format_dataset  - Load ``.pkl``, ``.npz`` or ``.json`` graphs.
    load_graph_dataset            - Dispatcher (file or directory).
    load_graph_data               - End-to-end loader returning the graph dict.
"""

import json
import os
import pickle

import numpy as np
import torch

from flockit_logger import get_logger

logger = get_logger(__name__)



def normalize_adjacency_matrix(adj_matrix: torch.Tensor) -> torch.Tensor:
    """
    Normalize adjacency matrix using the symmetric normalization.

    Computes D^(-1/2) * A * D^(-1/2) where D is the degree matrix.
    Uses element-wise broadcasting to avoid O(n^2) explicit diagonal matrix.

    Args:
        adj_matrix: Adjacency matrix of shape (num_nodes, num_nodes)

    Returns:
        Normalized adjacency matrix
    """
    # Add self-loops (preserve device and dtype)
    adj_matrix_with_loops = adj_matrix + torch.eye(
        adj_matrix.size(0), device=adj_matrix.device, dtype=adj_matrix.dtype
    )

    # Compute degree and D^(-1/2)
    degree = torch.sum(adj_matrix_with_loops, dim=1)
    degree_inv_sqrt = torch.pow(degree, -0.5)
    degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0.0

    # Symmetric normalization via broadcasting: (D^-1/2 * A) * D^-1/2
    # Avoids building full diagonal matrix — O(n^2) memory instead of 2*n^2
    normalized_adj = (
        adj_matrix_with_loops * degree_inv_sqrt.unsqueeze(1)
    ) * degree_inv_sqrt.unsqueeze(0)

    return normalized_adj


def split_graph_data(
    features: torch.Tensor,
    labels: torch.Tensor,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int | None = None,
) -> dict[str, torch.Tensor]:
    """
    Split graph data into training, validation, and test sets.

    Args:
        features: Node features tensor
        labels: Node labels tensor
        train_ratio: Ratio of nodes for training
        val_ratio: Ratio of nodes for validation
        test_ratio: Ratio of nodes for testing

    Returns:
        Dictionary containing train/val/test masks
    """
    num_nodes = features.size(0)
    if seed is not None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        indices = torch.randperm(num_nodes, generator=generator)
    else:
        indices = torch.randperm(num_nodes)

    train_size = int(num_nodes * train_ratio)
    val_size = int(num_nodes * val_ratio)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[indices[:train_size]] = True
    val_mask[indices[train_size:train_size + val_size]] = True
    test_mask[indices[train_size + val_size:]] = True

    return {
        'train_mask': train_mask,
        'val_mask': val_mask,
        'test_mask': test_mask
    }


def load_cora_format_dataset(
    data_dir: str,
    class_labels: list[str] | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
    """
    Load Cora format dataset from directory containing cora.content and cora.cites files.

    Args:
        data_dir: Directory path containing cora.content and cora.cites files

    Returns:
        Tuple of (features, adjacency, labels, num_nodes, num_features, num_classes)
    """
    content_file = os.path.join(data_dir, 'cora.content')
    cites_file = os.path.join(data_dir, 'cora.cites')

    if not os.path.exists(content_file):
        raise FileNotFoundError(f"Content file not found: {content_file}")
    if not os.path.exists(cites_file):
        raise FileNotFoundError(f"Cites file not found: {cites_file}")

    logger.info(f"Loading Cora format dataset from {data_dir}")

    logger.debug("Loading node content...")
    content_data = []

    with open(content_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:  # Skip empty lines
                parts = line.split('\t')
                if len(parts) > 2:  # Must have node_id, features, and label
                    content_data.append(parts)

    if not content_data:
        raise ValueError("No valid content data found")

    node_ids = []
    features_list = []
    labels_list = []

    for parts in content_data:
        node_id = int(parts[0])
        # Features are all columns except first (node_id) and last (label)
        features = [float(x) for x in parts[1:-1]]
        label = parts[-1].strip()

        node_ids.append(node_id)
        features_list.append(features)
        labels_list.append(label)

    node_id_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}
    num_nodes = len(node_ids)
    num_features = len(features_list[0]) if features_list else 0

    features = torch.tensor(features_list, dtype=torch.float32)

    # Use a deterministic, globally consistent label ordering.
    # Sorting ensures all clients map labels to the same indices.
    if class_labels is not None:
        # Enforce provided global labels and order
        unique_labels = list(class_labels)
        label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        # Validate all labels exist in provided class list
        unknown = sorted(set(labels_list) - set(unique_labels))
        if unknown:
            raise ValueError(
                f"Found labels not present in provided class_labels: {unknown}. "
                f"Please include them or ensure consistent dataset."
            )
        num_classes = len(unique_labels)
    else:
        unique_labels = sorted(set(labels_list))
        label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        num_classes = len(unique_labels)

    labels = torch.tensor([label_to_idx[label] for label in labels_list], dtype=torch.long)

    logger.info(f"Loaded {num_nodes} nodes with {num_features} features and {num_classes} classes")
    logger.debug(f"Class labels: {unique_labels}")

    logger.debug("Loading citation edges...")
    edges = []

    with open(cites_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:  # Skip empty lines
                parts = line.split('\t')
                if len(parts) >= 2:
                    try:
                        cited = int(parts[0])
                        citing = int(parts[1])
                        # Only add edge if both nodes exist in our dataset
                        if cited in node_id_to_idx and citing in node_id_to_idx:
                            cited_idx = node_id_to_idx[cited]
                            citing_idx = node_id_to_idx[citing]
                            edges.append((cited_idx, citing_idx))
                    except ValueError:
                        continue  # Skip invalid lines

    logger.info(f"Loaded {len(edges)} citation edges")

    adjacency = torch.zeros(num_nodes, num_nodes, dtype=torch.float32)

    for cited_idx, citing_idx in edges:
        # Create undirected graph by adding both directions
        adjacency[cited_idx, citing_idx] = 1.0
        adjacency[citing_idx, cited_idx] = 1.0

    num_edges = len(edges) * 2  # Undirected
    density = num_edges / (num_nodes * (num_nodes - 1))
    logger.info(f"Graph statistics: {num_nodes} nodes, {num_edges} edges, density: {density:.4f}")

    return features, adjacency, labels, num_nodes, num_features, num_classes


def load_standard_format_dataset(
    dataset_path: str,
    class_labels: list[str] | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
    """
    Load graph dataset from standard formats (.pkl, .npz, .json).

    Args:
        dataset_path: Path to the dataset file

    Returns:
        Tuple of (features, adjacency, labels, num_nodes, num_features, num_classes)
    """
    file_ext = os.path.splitext(dataset_path)[1].lower()

    try:
        if file_ext == '.pkl':
            with open(dataset_path, 'rb') as f:
                data = pickle.load(f)

            if isinstance(data, dict):
                features = torch.tensor(data['features'], dtype=torch.float32)
                adjacency = torch.tensor(data['adjacency'], dtype=torch.float32)
                labels = torch.tensor(data['labels'], dtype=torch.long)
            else:
                raise ValueError("Expected dictionary with 'features', 'adjacency', 'labels' keys")

        elif file_ext == '.npz':
            data = np.load(dataset_path)
            features = torch.tensor(data['features'], dtype=torch.float32)
            adjacency = torch.tensor(data['adjacency'], dtype=torch.float32)
            labels = torch.tensor(data['labels'], dtype=torch.long)

        elif file_ext == '.json':
            with open(dataset_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            features = torch.tensor(data['features'], dtype=torch.float32)
            adjacency = torch.tensor(data['adjacency'], dtype=torch.float32)
            labels = torch.tensor(data['labels'], dtype=torch.long)

        else:
            raise ValueError(f"Unsupported file format: {file_ext}. Supported formats: .pkl, .npz, .json")

    except Exception as e:
        logger.error(f"Failed to load dataset from {dataset_path}: {str(e)}")
        raise ValueError(f"Invalid dataset file: {str(e)}")

    num_nodes, num_features = features.shape
    # Determine num_classes possibly from provided class list
    inferred_num_classes = len(torch.unique(labels))
    if class_labels is not None:
        num_classes = len(class_labels)
        if labels.dtype in (torch.int32, torch.int64):
            max_label = int(labels.max().item())
            if max_label >= num_classes:
                raise ValueError(
                    f"Label value {max_label} exceeds provided class count {num_classes}. "
                    f"Please check data or class_labels."
                )
    else:
        num_classes = inferred_num_classes

    if adjacency.shape != (num_nodes, num_nodes):
        raise ValueError(f"Adjacency matrix shape {adjacency.shape} doesn't match number of nodes {num_nodes}")

    if labels.shape[0] != num_nodes:
        raise ValueError(f"Labels length {labels.shape[0]} doesn't match number of nodes {num_nodes}")

    logger.info(f"Loaded dataset: {num_nodes} nodes, {num_features} features, {num_classes} classes")

    return features, adjacency, labels, num_nodes, num_features, num_classes


def load_graph_dataset(
    dataset_path: str,
    class_labels: list[str] | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
    """
    Load graph dataset from file or directory.

    Supports both standard formats (.pkl, .npz, .json) and Cora dataset format (directory with cora.content and cora.cites).

    Args:
        dataset_path: Path to the dataset file or directory

    Returns:
        Tuple of (features, adjacency, labels, num_nodes, num_features, num_classes)

    Raises:
        FileNotFoundError: If dataset file/directory doesn't exist
        ValueError: If dataset format is invalid
    """
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    if os.path.isdir(dataset_path):
        logger.info(f"Loading Cora format dataset from directory: {dataset_path}")
        return load_cora_format_dataset(dataset_path, class_labels=class_labels)
    else:
        logger.info(f"Loading standard format dataset from file: {dataset_path}")
        return load_standard_format_dataset(dataset_path, class_labels=class_labels)


def load_graph_data(config, dataset_path: str) -> dict[str, torch.Tensor]:
    """
    Load and process graph data for a single client.

    Args:
        config: Configuration object containing data parameters
        dataset_path: Path to the dataset file or directory (must exist)

    Returns:
        Dictionary containing processed graph data

    Raises:
        FileNotFoundError: If dataset file/directory doesn't exist
    """
    data_args = config.data_args

    class_labels: list[str] | None = None
    if hasattr(config, 'data_args') and hasattr(config.data_args, 'class_labels'):
        raw_labels = config.data_args.class_labels
        if isinstance(raw_labels, (list, tuple)):
            class_labels = list(raw_labels)
    features, adj_matrix, labels, num_nodes, num_features, num_classes = load_graph_dataset(
        dataset_path, class_labels=class_labels
    )

    normalized_adj = normalize_adjacency_matrix(adj_matrix)

    split_seed = None
    if hasattr(config, "common_args") and bool(getattr(config.common_args, "enable_seed", False)):
        split_seed = int(getattr(config.common_args, "random_seed", 0))

    splits = split_graph_data(
        features=features,
        labels=labels,
        train_ratio=data_args.train_ratio,
        val_ratio=data_args.val_ratio,
        test_ratio=data_args.test_ratio,
        seed=split_seed,
    )

    graph_data = {
        'features': features,
        'adjacency': normalized_adj,
        'labels': labels,
        'num_nodes': num_nodes,
        'num_features': num_features,
        'num_classes': num_classes,
        **splits
    }

    logger.info(f"Processed graph data: {num_nodes} nodes, {num_features} features, {num_classes} classes")
    logger.info(f"Data splits: train={splits['train_mask'].sum().item()}, "
               f"val={splits['val_mask'].sum().item()}, test={splits['test_mask'].sum().item()}")

    return graph_data
