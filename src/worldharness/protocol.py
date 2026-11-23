"""Shared policy errors. Used by public episode plugins."""


class InvalidDecision(ValueError):
    """A policy reply consumed a turn without producing a usable command."""
