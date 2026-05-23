"""Minimum s-t cut stubs for API compatibility."""

from __future__ import annotations

from ...undirected import UndirectedGraph


class MinstcutObjective:
    def __init__(self, graph: UndirectedGraph, weights, terminal_weights):
        raise NotImplementedError("minstcut is not yet implemented in nifty-py")


MinstcutObjectiveUndirectedGraph = MinstcutObjective
