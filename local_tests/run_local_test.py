"""
run_local_test.py - Unified local federated learning simulation for all templates.

This script provides a single entry point to test any FLocKit template locally
without network communication. It simulates a federated learning loop with
configurable number of rounds and clients.

Supported templates:
    - llm_finetuning
    - automatic_speech_recognition
    - time_series_prediction
    - graph_node_classification

Usage:
    python run_local_test.py --conf <path_to_yaml>
    python run_local_test.py --conf <path_to_yaml> --num_rounds 5 --num_clients 3

Or use the per-template convenience wrappers (test_asr.py, test_llm.py, etc.).
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
import traceback

# ---------------------------------------------------------------------------
# Environment setup (must happen before any ML library imports)
# ---------------------------------------------------------------------------
# Default to a single visible GPU to avoid multi-GPU sharding issues.
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Ensure repo root is on sys.path so imports work from any directory.
_script_dir = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_script_dir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from omegaconf import OmegaConf

from flockit_logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the local test runner."""
    parser = argparse.ArgumentParser(
        prog="flockit-local-test",
        description=(
            "FLocKit (FLock.io) — unified local federated learning test runner."
        ),
        epilog="FLocKit · FLock.io  ·  https://flock.io",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--conf",
        "--config",
        type=str,
        required=True,
        help="Path to the template YAML configuration file.",
        dest="config",
    )
    parser.add_argument(
        "--num_rounds",
        type=int,
        default=3,
        help="Number of federated learning rounds to simulate.",
    )
    parser.add_argument(
        "--num_clients",
        type=int,
        default=3,
        help="Number of simulated clients per round.",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Override data_args.data_path in the config.",
    )
    parser.add_argument(
        "--data_source",
        type=str,
        default=None,
        help="Override data_args.data_source (e.g., 'local' or 'huggingface').",
    )
    parser.add_argument(
        "--data_indices_path",
        type=str,
        default=None,
        help="Path to a JSON file with dataset row indices (client split).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Configuration loading
# ---------------------------------------------------------------------------

def load_config(config_path: str, **overrides) -> OmegaConf:
    """
    Load a YAML config file and apply optional CLI overrides.

    Args:
        config_path: Path to the YAML configuration file.
        **overrides: Optional key-value overrides for data_path, data_source,
                     data_indices_path.

    Returns:
        Loaded OmegaConf DictConfig.
    """
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    cfg = OmegaConf.load(config_path)
    logger.info(f"Loaded configuration from: {config_path}")

    # Apply CLI overrides
    data_path = overrides.get("data_path")
    data_source = overrides.get("data_source")
    data_indices_path = overrides.get("data_indices_path")

    if data_path or data_source or data_indices_path:
        if not hasattr(cfg, "data_args"):
            cfg.data_args = OmegaConf.create({})
        if data_path:
            cfg.data_args.data_path = str(data_path)
            logger.info(f"CLI override: data_path = {data_path}")
        if data_source:
            cfg.data_args.data_source = str(data_source)
            logger.info(f"CLI override: data_source = {data_source}")
        if data_indices_path:
            cfg.data_args.data_indices_path = str(data_indices_path)
            logger.info(f"CLI override: data_indices_path = {data_indices_path}")

    # Validate minimum required fields
    if not hasattr(cfg, "common_args") or not hasattr(cfg.common_args, "template_name"):
        raise ValueError("Config must include 'common_args.template_name'")

    return cfg


# ---------------------------------------------------------------------------
# Federated learning simulation
# ---------------------------------------------------------------------------

def run_federated_simulation(
    task_model,
    num_rounds: int = 3,
    num_clients: int = 3,
) -> None:
    """
    Simulate federated learning locally.

    Executes a configurable number of FL rounds, each consisting of:
        1. Client-local training (simulated by training ``num_clients`` times)
        2. Parameter aggregation via the model's aggregate() method
        3. Global evaluation via the model's evaluate() method

    Args:
        task_model: Initialized FLocKit model (any template).
        num_rounds: Number of FL rounds to simulate.
        num_clients: Number of simulated clients per round.
    """
    logger.info(
        f"Starting federated learning simulation: "
        f"{num_rounds} rounds, {num_clients} clients"
    )

    # --- Round 0: baseline ---
    logger.info("[Round 0] Initial training ...")
    t0 = time.time()
    params = task_model.train()
    logger.info(f"[Round 0] Training completed in {time.time() - t0:.1f}s")

    # Simulate aggregation from multiple clients
    logger.info(f"[Round 0] Aggregating {num_clients} client updates ...")
    client_updates = [copy.deepcopy(params) for _ in range(num_clients)]
    params = task_model.aggregate(client_updates)

    # Baseline evaluation
    loss = task_model.evaluate(params)
    logger.info(f"[Round 0] Baseline evaluation loss: {loss}")

    best_loss = loss
    best_round = 0

    # --- Rounds 1..N ---
    for round_idx in range(1, num_rounds + 1):
        logger.info(f"{'=' * 60}")
        logger.info(f"[Round {round_idx}/{num_rounds}]")
        logger.info(f"{'=' * 60}")

        # Client-local training
        t0 = time.time()
        client_updates = []
        for client_id in range(num_clients):
            logger.info(f"  Client {client_id + 1}/{num_clients}: training ...")
            updated_params = task_model.train(params)
            client_updates.append(updated_params)

        elapsed = time.time() - t0
        logger.info(f"  All {num_clients} clients finished in {elapsed:.1f}s")

        # Aggregation
        params = task_model.aggregate(client_updates)
        logger.info(f"  Aggregated {num_clients} client updates")

        # Evaluation
        loss = task_model.evaluate(params)
        logger.info(f"  Evaluation loss: {loss}")

        # Track best
        try:
            loss_val = float(loss)
            if loss_val < float(best_loss):
                best_loss = loss_val
                best_round = round_idx
                logger.info(f"  >>> New best loss: {best_loss:.6f} at round {best_round}")
        except (ValueError, TypeError):
            pass

    # --- Summary ---
    logger.info(f"{'=' * 60}")
    logger.info("Federated Learning Simulation Complete")
    logger.info(f"  Total rounds:  {num_rounds}")
    logger.info(f"  Clients/round: {num_clients}")
    logger.info(f"  Best loss:     {best_loss} (round {best_round})")
    logger.info(f"{'=' * 60}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Main entry point for the unified local test runner."""
    args = parse_args()

    try:
        # Load configuration
        cfg = load_config(
            args.config,
            data_path=args.data_path,
            data_source=args.data_source,
            data_indices_path=args.data_indices_path,
        )

        template_name = cfg.common_args.template_name
        logger.info(f"Template: {template_name}")

        # Initialize the task model via the template registry
        from bootstrap import init
        logger.info("Initializing task model ...")
        task_model = init(cfg)
        logger.info("Task model initialized successfully")

        # Run federated learning simulation
        run_federated_simulation(
            task_model,
            num_rounds=args.num_rounds,
            num_clients=args.num_clients,
        )

        logger.info("Local test completed successfully.")

    except FileNotFoundError as exc:
        logger.error(f"Configuration file not found: {exc}")
        sys.exit(1)
    except ValueError as exc:
        logger.error(f"Configuration error: {exc}")
        sys.exit(1)
    except ImportError as exc:
        logger.error(f"Missing dependency: {exc}")
        sys.exit(1)
    except KeyboardInterrupt:
        logger.warning("Interrupted by user.")
        sys.exit(130)
    except Exception as exc:
        logger.error(f"Unexpected error: {exc}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
