"""
flock_model.py - Abstract base class for FLock federated learning models.

Defines the ``FlockModel`` interface that every federated learning model in
FLocKit must implement. The four abstract methods correspond to the core
operations of the FLock protocol; ``get_model_info`` is an optional hook
that returns metadata about the model configuration (LoRA settings, base
model name, ...).

Key Class:
    FlockModel      - Abstract base class for federated learning models.

Public API:
    init_dataset    - Load and prepare the local dataset.
    train           - Perform one round of local training.
    evaluate        - Evaluate a set of global parameters locally.
    aggregate       - Merge parameters from multiple clients (FedAvg, ...).
    get_model_info  - Optional hook returning model configuration metadata.

Usage:
    from flock_sdk import FlockModel

    class MyModel(FlockModel):
        def init_dataset(self, dataset_path: str) -> None: ...
        def train(self, parameters: bytes | None, comm_round_idx: int | None = None) -> bytes: ...
        def evaluate(self, parameters: bytes | None) -> float: ...
        def aggregate(self, parameters_list: list[bytes], comm_round_idx: int | None = None) -> bytes: ...
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class FlockModel(ABC):
    """
    Abstract base class for all federated learning models in FLocKit.

    Subclasses must implement the four abstract methods that map to the FLock
    protocol lifecycle.  The optional ``get_model_info`` method can be overridden
    to expose model configuration to the aggregation server.

    Lifecycle (per communication round):
        1. Server calls ``train(global_params)`` on each client.
        2. Server calls ``evaluate(global_params)`` on designated voters.
        3. Server calls ``aggregate(params_list)`` to merge client updates.
    """

    # -------------------------------------------------------------------------
    # Abstract interface — subclasses MUST implement these
    # -------------------------------------------------------------------------

    @abstractmethod
    def init_dataset(self, dataset_path: str) -> None:
        """
        Load and prepare the local dataset for training and evaluation.

        This method is called once during initialisation.  Implementations
        should load data from *dataset_path*, perform any required
        preprocessing (tokenisation, splitting, feature extraction), and
        store the resulting datasets as instance attributes.

        Args:
            dataset_path: Path to the dataset file or directory.
        """

    @abstractmethod
    def train(
        self,
        parameters: bytes | None,
        *,
        comm_round_idx: int | None = None,
    ) -> bytes:
        """
        Perform one round of local training.

        Workflow:
            1. If *parameters* is not ``None``, deserialise and load them into
               the local model (these are the latest global parameters).
            2. Train the model on the local dataset for the configured number
               of epochs.
            3. Serialise the updated model parameters and return them.

        Args:
            parameters: Serialised global model parameters from the server.
                ``None`` on the very first training round when no global
                model exists yet.
            comm_round_idx: Optional communication round index supplied by
                the coordinator. Templates may ignore this value.

        Returns:
            Serialised updated model parameters after local training.
        """

    @abstractmethod
    def evaluate(self, parameters: bytes | None) -> float:
        """
        Evaluate a set of model parameters on the local dataset.

        Workflow:
            1. If *parameters* is not ``None``, deserialise and load them into
               the local model.
            2. Run evaluation on the local validation / test set.
            3. Return a scalar loss value (lower is better).

        Args:
            parameters: Serialised model parameters to evaluate.  ``None`` on
                the first round, in which case the locally-initialised model
                should be evaluated.

        Returns:
            Evaluation loss as a float.  Must be finite; non-finite values are
            replaced with a fallback by the SDK server.
        """

    @abstractmethod
    def aggregate(
        self,
        parameters_list: list[bytes],
        *,
        comm_round_idx: int | None = None,
    ) -> bytes:
        """
        Aggregate model parameters from multiple clients.

        The default expectation is **FedAvg** (simple parameter averaging), but
        subclasses may implement other strategies.

        Args:
            parameters_list: A list of serialised parameter sets, one per
                participating client.
            comm_round_idx: Optional communication round index supplied by
                the coordinator. Templates may ignore this value.

        Returns:
            Serialised aggregated model parameters.
        """

    # -------------------------------------------------------------------------
    # Optional hooks — subclasses MAY override these
    # -------------------------------------------------------------------------

    def get_model_info(self) -> dict:
        """
        Return metadata about the model configuration.

        This is used by the aggregation server to persist information needed
        to reload and use the trained adapter / model weights (e.g. base
        model name, LoRA rank, target modules).

        Override this in subclasses that use LoRA or other adapter methods.

        Returns:
            A dictionary with model metadata.  The default implementation
            returns an empty dict.
        """
        return {}
