"""Stores the last known-good hyperparameters so they can be restored."""

from typing import Any


class Rollback:
    """
    Holds a copy of the last configuration accepted as good.

    Only hyperparameters are stored: model weights and optimizer state are
    not, so a rollback cannot undo divergence that has already happened.
    """

    def __init__(self):
        self._last_good_params: dict[str, Any] | None = None

    def update(self, params: dict[str, Any]) -> None:
        """Remember `params` (a copy) as the last good configuration."""
        self._last_good_params = params.copy()

    def rollback(self) -> dict[str, Any]:
        """
        Return a copy of the last good configuration.

        Raises:
            RuntimeError: No configuration has been stored yet.
        """
        if self._last_good_params is None:
            raise RuntimeError("No safe parameters available for rollback")

        return self._last_good_params.copy()
