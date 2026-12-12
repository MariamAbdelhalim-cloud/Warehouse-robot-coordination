import heapq
from typing import Dict, List, Tuple

from task1_environment import WarehouseEnv


class IndependentAStarPlanner:
    """Single-agent 2D spatial planner supporting standard A*, Weighted A*, UCS, and 90-degree turn penalties."""

    DIRECTIONS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]

    def __init__(self, env: WarehouseEnv):
        self.env = env

    @staticmethod
    def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> float:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def turn_cost(self, prev_dir: Tuple[int, int], new_dir: Tuple[int, int], turn_penalty: float) -> float:
        if new_dir == (0, 0) or prev_dir == (0, 0):
            return 0.0
        if prev_dir == new_dir:
            return 0.0
        if prev_dir[0] == -new_dir[0] and prev_dir[1] == -new_dir[1]:
            return turn_penalty * 1.5
        return turn_penalty

    def plan_static(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        init_heading: Tuple[int, int] = (0, 1),
        mode: str = "astar",
        weight: float = 1.6,
        turn_penalty: float = 0.35,
    ) -> List[Tuple[int, int]]:
        if start == goal:
            return [start]

        h_weight = 0.0 if mode == "ucs" else (weight if mode == "weighted_astar" else 1.0)
        open_heap = []
        start_h = h_weight * self.manhattan(start, goal)
        heapq.heappush(open_heap, (start_h, 0.0, start, init_heading))

        came_from: Dict[Tuple[Tuple[int, int], Tuple[int, int]], Tuple[Tuple[int, int], Tuple[int, int]]] = {}
        g_score = {(start, init_heading): 0.0}

        while open_heap:
            _, g, curr, heading = heapq.heappop(open_heap)
            if curr == goal:
                path = [curr]
                state = (curr, heading)
                while state in came_from:
                    state = came_from[state]
                    path.append(state[0])
                path.reverse()
                return path

            for dr, dc in self.DIRECTIONS[1:]:
                nr, nc = curr[0] + dr, curr[1] + dc
                if not self.env.is_walkable(nr, nc):
                    continue
                new_dir = (dr, dc)
                step_cost = self.env.get_step_cost(nr, nc) + self.turn_cost(heading, new_dir, turn_penalty)
                tentative_g = g + step_cost
                next_state = ((nr, nc), new_dir)
                if tentative_g < g_score.get(next_state, float("inf")):
                    g_score[next_state] = tentative_g
                    came_from[next_state] = (curr, heading)
                    f = tentative_g + h_weight * self.manhattan((nr, nc), goal)
                    heapq.heappush(open_heap, (f, tentative_g, (nr, nc), new_dir))

        return [start]
