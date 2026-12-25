"""Combine positions assuming one underlying and a common option expiry."""

from dataclasses import dataclass, field
from math import fsum, inf, isclose

from .instruments import EuropeanCall, EuropeanPut, Underlying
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

    def entry_cost(self):
        """Positive for a net payment, negative for a net credit."""
        return fsum(p.quantity * p.premium for p in self.positions)

    def _breakpoints(self):
        strikes = {p.instrument.strike for p in self.positions if isinstance(p.instrument, (EuropeanCall, EuropeanPut))}
        return sorted({0.0, *strikes})

    def _final_slope(self):
        # Above the highest strike, only calls and the underlying move with spot.
        slope = fsum(p.quantity for p in self.positions if isinstance(p.instrument, (EuropeanCall, Underlying)))
        return 0.0 if isclose(slope, 0.0, abs_tol=1e-12) else slope

    def max_profit(self):
        if self._final_slope() > 0:
            return inf
        return max(0.0, max(self.pnl(spot) for spot in self._breakpoints()))

    def max_loss(self):
        if self._final_slope() < 0:
            return inf
        return max(0.0, -min(self.pnl(spot) for spot in self._breakpoints()))

#check again!
    def break_even_ranges(self):
        """Each pair is a zero-P&L interval. Equal endpoints mean a single price."""
        spots = self._breakpoints()
        values = [self.pnl(spot) for spot in spots]
        values = [0.0 if isclose(value, 0.0, abs_tol=1e-10) else value for value in values]
        ranges = []
        for i, spot in enumerate(spots):
            value = values[i]
            if value == 0:
                if i > 0 and values[i - 1] == 0:
                    ranges[-1] = (ranges[-1][0], spot)
                else:
                    ranges.append((spot, spot))
            elif i > 0 and values[i - 1] * value < 0:
                # Between strikes, P&L is a straight line.
                slope = (value - values[i - 1]) / (spot - spots[i - 1])
                root = spot - value / slope
                ranges.append((root, root))

        slope = self._final_slope()
        if slope * values[-1] < 0:
            root = spots[-1] - values[-1] / slope
            ranges.append((root, root))
        elif slope == 0 and values[-1] == 0:
            ranges[-1] = (ranges[-1][0], inf)
        return ranges

    def break_even_points(self):
        """Isolated break-even prices, excluding flat intervals."""
        return [low for low, high in self.break_even_ranges() if low == high]
