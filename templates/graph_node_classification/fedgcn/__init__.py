"""
FedGCN implementation for federated graph neural networks.

This module implements a simple federated Graph Convolutional Network
using node classification on synthetic graph data.
"""

from .flock_model_fedgcn import FLockModelFedGCN
from .model.simple_gcn import SimpleGCN

__all__ = ['FLockModelFedGCN', 'SimpleGCN']
