from src.game.abstract_board import Board
from typing import Self
import torch
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class NumPyBoard(Board):
    def __init__(self, tensor: torch.Tensor = None, value: int = None):
        """Creates a new instance of the Board which uses NumPy Arrays in the implementation.
        Args:
            tensor: the current board state as a Tensor of Player by Row by Column, with a 1 where that player has a piece and 0 otherwise. Defaults to empty
            value: the utility of the game to player 0, same as defined in get_value()
            """
        self.players, self.rows, self.cols = Board.SHAPE
        self.board = np.zeros((self.players, self.rows, self.cols)) if tensor is None else tensor.numpy()
        self.value = value

    def get_legal_moves(self) -> list[bool]:
        """Returns a mask to communicate whether each column is a legal move
        Returns: list[bool] with size equal to the number of columns, which contains True when that column is currently a legal move and False otherwise
            """
        # if neither player 0 nor player 1 has a piece in the 0th (highest) space in the column, it is a valid space
        if self.value is not None:
            return [False for i in range(self.cols)]
        else:
            return [not (self.board[0, 0, col] or self.board[1, 0, col]) for col in range(self.cols)]

    def make_move(self, player: int, column: int):
        """Updates the board with the given move.
        Args:
            player: the number of the player (0 or 1) who is making the move
            column: the zero-indexed column number where the move is to be made
        Raises:
            RuntimeError: when the game is already finished (won, lost, or tied)
            ValueError: when column is not a legal move"""
        if self.get_value() is not None:
            raise RuntimeError("Attempted to make move when game is finished.")

        for height in reversed(range(self.rows)):
            if not self.board[0, height, column] and not self.board[1, height, column]:
                self.board[player, height, column] = 1
                self.__update_status(player, self.rows - height - 1, column)
                return

        raise ValueError(f"Invalid Move: Column {column} is full.")

    def __update_status(self, player: int, row: int, col: int):
        """Checks for a win or tie resulting from a player making a given move and updates the game state
        Args:
            player: the player (0 or 1) making the move
            row and col: the location of the move
                """

        # check if the latest move resulted in a win
        vertical = self.board[player, :, col]
        horizontal = self.board[player, row, :]
        diagonal_down = self.board[player].diagonal(col - row)
        diagonal_up = np.fliplr(self.board[player]).diagonal(row - col)

        full = [1, 1, 1, 1]
        for line in vertical, horizontal, diagonal_down, diagonal_up:
            if len(line) >= len(full):
                windows = sliding_window_view(line, window_shape=len(full))
                if np.any(np.all(windows == full, axis=1)):
                    match player:
                        case 0:
                            self.value = 1
                        case 1:
                            self.value = -1
                    return

        # check for a tie
        if True not in self.get_legal_moves():
            self.value = 0

    def get_value(self) -> int:
        """Returns the utility of the game from the perspective of player 0.
        Returns: 1 if win, -1 if loss, 0 if tie, None if in progress """
        return self.value

    def clone(self, flip: bool = False) -> Self:
        """Creates a new instance of NumPyBoard with the same board state
        Args:
            flip: whether players 0 and 1 should be swapped, defaults to not swapped"""
        curr_tensor = self.to_tensor().clone().detach()

        if not flip:
            new_board = NumPyBoard(curr_tensor, self.value)
        else:
            flipped_tensor = torch.Tensor([curr_tensor[1], curr_tensor[0]])
            flipped_winner = None if self.value is None else (-1 * self.value)
            new_board = NumPyBoard(flipped_tensor, flipped_winner)

        return new_board

    def to_tensor(self) -> torch.Tensor:
        """Returns a torch.float32 Tensor representing the board state
        Returns: a pytorch Tensor representing the current board state. Player by Row by Column, with 1s where there are pieces and 0s everywhere else.
           """
        # Batch, Channels, Height, Width as 0, Players (2), Height (6), Width (7)
        return torch.from_numpy(self.board).float()

    def __repr__(self):

        num_rows, num_cols = self.board.shape[1], self.board.shape[2]
        rows = []

        for row in range(num_rows):
            row_chars = []
            for col in range(num_cols):
                if self.board[0, row, col]:
                    row_chars.append(" o ")
                elif self.board[1, row, col]:
                    row_chars.append(" x ")
                else:
                    row_chars.append(" - ")
            rows.append("".join(row_chars))

        return "\n".join(rows)

