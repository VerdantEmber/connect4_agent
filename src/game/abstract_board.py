from abc import ABC, abstractmethod
from typing import Self
from torch import Tensor


class Board(ABC):
    SHAPE = (2, 6, 7)

    @abstractmethod
    def get_legal_moves(self) -> tuple:
        """Returns a mask as a tuple of ints with a 1 for the column where a piece may be played and a 0 otherwise"""
        pass

    @abstractmethod
    def make_move(self, player: int, column: int):
        """Updates the board with the given move."""
        pass

    @abstractmethod
    def get_value(self) -> int:
        """Returns the winner of the game. 1 if current player, -1 if other player, 0 if tie, None if in progress """
        pass

    @abstractmethod
    def clone(self) -> Self:
        """Creates a copy of the current """
        pass

    @abstractmethod
    def to_tensor(self) -> Tensor:
        """Returns a Tensor representing the board state"""
        # Batch, Channels, Height, Width
        pass