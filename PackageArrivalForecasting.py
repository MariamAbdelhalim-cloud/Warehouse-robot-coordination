import math
import random
from collections import deque
from typing import List, Tuple

from task1_environment import WarehouseEnv


class DemandForecasterNN:
    """2-layer MLP trained online to forecast package arrival patterns and a live 2D congestion heatmap."""

    def __init__(self, rows: int, cols: int, hidden_dim: int = 16, lr: float = 0.03):
        self.rows = rows
        self.cols = cols
        self.input_dim = 6
        self.hidden_dim = hidden_dim
        self.lr = lr

        rng = random.Random(42)
        self.W1 = [[rng.gauss(0.0, 0.35) for _ in range(hidden_dim)] for _ in range(self.input_dim)]
        self.b1 = [0.0 for _ in range(hidden_dim)]
        self.W2 = [rng.gauss(0.0, 0.35) for _ in range(hidden_dim)]
        self.b2 = 0.0

        self.arrival_history: deque = deque(maxlen=250)
        self.zone_counts = [[0.0 for _ in range(cols)] for _ in range(rows)]
        self.heatmap = [[0.0 for _ in range(cols)] for _ in range(rows)]
        self.loss_history: List[float] = []

    def _featurize(self, tick: int, r: int, c: int, rush_ratio: float, load_factor: float) -> List[float]:
        phase = (tick % 120) / 120.0 * 2.0 * math.pi
        return [
            math.sin(phase),
            math.cos(phase),
            r / max(1, self.rows - 1),
            c / max(1, self.cols - 1),
            rush_ratio,
            load_factor,
        ]

    def _forward_single(self, x: List[float]) -> Tuple[float, List[float]]:
        a1 = []
        for h in range(self.hidden_dim):
            s = self.b1[h]
            for i in range(self.input_dim):
                s += x[i] * self.W1[i][h]
            a1.append(s if s > 0.0 else 0.0)

        z2 = self.b2
        for h in range(self.hidden_dim):
            z2 += a1[h] * self.W2[h]
        z2 = max(-15.0, min(15.0, z2))
        out = 1.0 / (1.0 + math.exp(-z2))
        return out, a1

    def record_arrival(self, tick: int, pos: Tuple[int, int], rush: bool, active_packages: int) -> None:
        r, c = pos
        self.zone_counts[r][c] += 1.5 if rush else 1.0
        self.arrival_history.append((tick, r, c, 1.0 if rush else 0.0, min(1.0, active_packages / 12.0)))
        self._train_step()

    def _train_step(self) -> None:
        if len(self.arrival_history) < 6:
            return
        batch = random.sample(list(self.arrival_history), min(16, len(self.arrival_history)))
        max_count = max(1.0, max(max(row) for row in self.zone_counts))

        samples: List[Tuple[List[float], float]] = []
        for tick, r, c, rush_flag, load_factor in batch:
            samples.append(
                (
                    self._featurize(tick, r, c, rush_flag, load_factor),
                    min(1.0, (self.zone_counts[r][c] / max_count) * 0.8 + 0.2 * rush_flag),
                )
            )
            nr = random.randint(0, self.rows - 1)
            nc = random.randint(0, self.cols - 1)
            samples.append(
                (
                    self._featurize(tick, nr, nc, rush_flag, load_factor),
                    min(1.0, (self.zone_counts[nr][nc] / max_count) * 0.7),
                )
            )

        n = len(samples)
        dW1 = [[0.0 for _ in range(self.hidden_dim)] for _ in range(self.input_dim)]
        db1 = [0.0 for _ in range(self.hidden_dim)]
        dW2 = [0.0 for _ in range(self.hidden_dim)]
        db2 = 0.0
        total_loss = 0.0

        for x, target in samples:
            pred, a1 = self._forward_single(x)
            err = pred - target
            total_loss += err * err
            dz2 = err * pred * (1.0 - pred)
            db2 += dz2
            for h in range(self.hidden_dim):
                dW2[h] += a1[h] * dz2
                if a1[h] > 0.0:
                    dz1 = dz2 * self.W2[h]
                    db1[h] += dz1
                    for i in range(self.input_dim):
                        dW1[i][h] += x[i] * dz1

        self.loss_history.append(total_loss / n)
        scale = self.lr / n
        self.b2 -= scale * db2
        for h in range(self.hidden_dim):
            self.W2[h] -= scale * dW2[h]
            self.b1[h] -= scale * db1[h]
            for i in range(self.input_dim):
                self.W1[i][h] -= scale * dW1[i][h]

    def update_heatmap(self, env: WarehouseEnv) -> List[List[float]]:
        pending = [p for p in env.packages if p.status == "pending"]
        rush_ratio = sum(1 for p in pending if p.rush) / max(1, len(pending))
        load_factor = min(1.0, len(pending) / 10.0)

        for r in range(self.rows):
            for c in range(self.cols):
                self.zone_counts[r][c] *= 0.992

        traffic_map = [[0.0 for _ in range(self.cols)] for _ in range(self.rows)]
        for rob in env.robots:
            rr, rc = rob.pos
            traffic_map[rr][rc] += 0.55
            for pr, pc in rob.path[:8]:
                traffic_map[pr][pc] += 0.15

        for pkg in pending:
            pr, pc = pkg.pickup
            traffic_map[pr][pc] += 0.45 if pkg.rush else 0.25

        blended = [[0.0 for _ in range(self.cols)] for _ in range(self.rows)]
        max_val = 0.0
        for r in range(self.rows):
            for c in range(self.cols):
                if not env.is_walkable(r, c):
                    continue
                nn_pred, _ = self._forward_single(self._featurize(env.tick + 5, r, c, rush_ratio, load_factor))
                traf = min(1.0, traffic_map[r][c])
                val = 0.55 * nn_pred + 0.45 * traf
                blended[r][c] = val
                if val > max_val:
                    max_val = val

        if max_val > 1e-6:
            for r in range(self.rows):
                for c in range(self.cols):
                    blended[r][c] /= max_val

        self.heatmap = blended
        return self.heatmap

    def get_top_hotspot_aisles(self, env: WarehouseEnv, k: int = 3) -> List[Tuple[int, int]]:
        candidates = []
        occupied = {rob.pos for rob in env.robots}
        for r, c in env.shelf_adjacent_pickups:
            if env.is_walkable(r, c) and (r, c) not in occupied:
                candidates.append((self.heatmap[r][c], (r, c)))
        candidates.sort(key=lambda x: x[0], reverse=True)
        return [pos for _, pos in candidates[:k]]
