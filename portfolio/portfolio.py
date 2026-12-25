"""Combine positions assuming one underlying and a common option expiry."""

from dataclasses import dataclass, field

from .positions import Position


@dataclass
class Portfolio:
    positions: list[Position] = field(default_factory=list)

    def add(self, position: Position):
        self.positions.append(position)

    def payoff(self, spot):
        return sum(position.payoff(spot) for position in self.positions)

    def pnl(self, spot):
        return sum(position.pnl(spot) for position in self.positions)
