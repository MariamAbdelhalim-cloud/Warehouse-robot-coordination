import heapq
from typing import Dict, List, Tuple

from independent_astar import IndependentAStarPlanner
from task1_environment import Robot, WarehouseEnv


class SpaceTimePathfinder(IndependentAStarPlanner):
    """Extends single-agent search into (row, col, t) space-time with vertex & edge conflict avoidance."""

    def plan_spacetime(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        start_time: int,
        vertex_reservations: Dict[Tuple[int, int, int], int],
        edge_reservations: Dict[Tuple[Tuple[int, int], Tuple[int, int], int], int],
        robot_id: int,
        init_heading: Tuple[int, int] = (0, 1),
        mode: str = "astar",
        weight: float = 1.4,
        turn_penalty: float = 0.35,
        max_horizon: int = 120,
    ) -> List[Tuple[int, int]]:
        if start == goal:
            return [start]

        h_weight = 0.0 if mode == "ucs" else (weight if mode == "weighted_astar" else 1.0)
        start_state = (start[0], start[1], start_time, init_heading)
        open_heap = []
        heapq.heappush(open_heap, (h_weight * self.manhattan(start, goal), 0.0, start_state))

        came_from: Dict[Tuple, Tuple] = {}
        g_score: Dict[Tuple, float] = {start_state: 0.0}
        best_fallback = start_state
        best_dist = self.manhattan(start, goal)

        while open_heap:
            _, g, state = heapq.heappop(open_heap)
            r, c, t, heading = state

            if (r, c) == goal:
                return self._reconstruct_spacetime(came_from, state)

            if t - start_time >= max_horizon:
                continue

            for dr, dc in self.DIRECTIONS:
                nr, nc = r + dr, c + dc
                if not self.env.is_walkable(nr, nc):
                    continue

                dwell = self.env.get_dwell_ticks(nr, nc) if (dr, dc) != (0, 0) else 0
                next_t = t + 1 + dwell

                conflict = False
                for check_t in range(t + 1, next_t + 1):
                    owner = vertex_reservations.get((nr, nc, check_t))
                    if owner is not None and owner != robot_id:
                        conflict = True
                        break
                if conflict:
                    continue

                if (dr, dc) != (0, 0):
                    edge_owner = edge_reservations.get(((nr, nc), (r, c), t + 1))
                    if edge_owner is not None and edge_owner != robot_id:
                        continue

                new_heading = heading if (dr, dc) == (0, 0) else (dr, dc)
                wait_penalty = 1.15 if (dr, dc) == (0, 0) else 0.0
                move_cost = (
                    wait_penalty
                    if (dr, dc) == (0, 0)
                    else self.env.get_step_cost(nr, nc) + self.turn_cost(heading, new_heading, turn_penalty)
                )

                tentative_g = g + move_cost
                next_state = (nr, nc, next_t, new_heading)

                if tentative_g < g_score.get(next_state, float("inf")):
                    g_score[next_state] = tentative_g
                    came_from[next_state] = state
                    dist_to_goal = self.manhattan((nr, nc), goal)
                    if dist_to_goal < best_dist:
                        best_dist = dist_to_goal
                        best_fallback = next_state
                    f = tentative_g + h_weight * dist_to_goal
                    heapq.heappush(open_heap, (f, tentative_g, next_state))

        return self._reconstruct_spacetime(came_from, best_fallback)

    @staticmethod
    def _reconstruct_spacetime(came_from: Dict[Tuple, Tuple], end_state: Tuple) -> List[Tuple[int, int]]:
        chain = [end_state]
        curr = end_state
        while curr in came_from:
            curr = came_from[curr]
            chain.append(curr)
        chain.reverse()

        expanded_path: List[Tuple[int, int]] = []
        for i, st in enumerate(chain):
            r, c, t, _ = st
            if i == 0:
                expanded_path.append((r, c))
            else:
                prev_t = chain[i - 1][2]
                dt = max(1, t - prev_t)
                for _ in range(dt):
                    expanded_path.append((r, c))
        return expanded_path


class MAPFCoordinator:
    """Prioritized Space-Time MAPF coordinator with dynamic priority ordering and instant obstacle re-planning."""

    def __init__(self, env: WarehouseEnv, planner: SpaceTimePathfinder):
        self.env = env
        self.planner = planner
        self.vertex_table: Dict[Tuple[int, int, int], int] = {}
        self.edge_table: Dict[Tuple[Tuple[int, int], Tuple[int, int], int], int] = {}
        self.search_mode = "astar"
        self.turn_penalty = 0.35

    def _clear_robot_reservations(self, robot_id: int) -> None:
        self.vertex_table = {k: v for k, v in self.vertex_table.items() if v != robot_id}
        self.edge_table = {k: v for k, v in self.edge_table.items() if v != robot_id}

    def _reserve_path(self, robot_id: int, path: List[Tuple[int, int]], start_tick: int) -> None:
        self._clear_robot_reservations(robot_id)
        for offset, pos in enumerate(path):
            t = start_tick + offset
            self.vertex_table[(pos[0], pos[1], t)] = robot_id
            if offset > 0:
                prev_pos = path[offset - 1]
                if prev_pos != pos:
                    self.edge_table[(prev_pos, pos, t)] = robot_id

        if path:
            last_pos = path[-1]
            last_t = start_tick + len(path) - 1
            for extra in range(1, 6):
                self.vertex_table[(last_pos[0], last_pos[1], last_t + extra)] = robot_id

    def _robot_priority_key(self, robot: Robot) -> Tuple[int, int, float, int]:
        has_rush = any(p.rush for p in robot.carrying) or any(p.rush for p in robot.assigned_queue)
        low_bat = 1 if robot.battery < 25.0 else 0
        carrying_count = len(robot.carrying)
        return (
            0 if has_rush else 1,
            0 if low_bat else 1,
            -carrying_count,
            robot.robot_id,
        )

    def plan_for_robot(self, robot: Robot, goal: Tuple[int, int]) -> List[Tuple[int, int]]:
        robot.target_pos = goal
        path = self.planner.plan_spacetime(
            start=robot.pos,
            goal=goal,
            start_time=self.env.tick,
            vertex_reservations=self.vertex_table,
            edge_reservations=self.edge_table,
            robot_id=robot.robot_id,
            init_heading=robot.heading,
            mode=self.search_mode,
            turn_penalty=self.turn_penalty,
        )
        robot.path = path
        self._reserve_path(robot.robot_id, path, self.env.tick)
        return path

    def replan_all_active(self, force_all: bool = False) -> int:
        ordered_robots = sorted(self.env.robots, key=self._robot_priority_key)
        replanned = 0

        if force_all:
            self.vertex_table.clear()
            self.edge_table.clear()

            static_robots = [
                rob
                for rob in ordered_robots
                if rob.state in ("charging", "idle") or rob.target_pos is None
            ]
            active_robots = [
                rob
                for rob in ordered_robots
                if rob.state not in ("charging", "idle") and rob.target_pos is not None
            ]
            for rob in static_robots:
                self._reserve_path(rob.robot_id, [rob.pos], self.env.tick)
            for rob in active_robots:
                self.plan_for_robot(rob, rob.target_pos)
                replanned += 1
            return replanned

        for rob in ordered_robots:
            if rob.state in ("charging", "idle") or rob.target_pos is None:
                self._reserve_path(rob.robot_id, [rob.pos], self.env.tick)
                continue

            path_blocked = any(not self.env.is_walkable(r, c) for (r, c) in rob.path)
            if force_all or path_blocked or len(rob.path) <= 1:
                self.plan_for_robot(rob, rob.target_pos)
                replanned += 1
            else:
                self._reserve_path(rob.robot_id, rob.path, self.env.tick)

        return replanned

    def handle_dynamic_obstacle(self, r: int, c: int) -> int:
        affected = 0
        ordered_robots = sorted(self.env.robots, key=self._robot_priority_key)
        for rob in ordered_robots:
            if (r, c) in rob.path and rob.target_pos is not None:
                self.plan_for_robot(rob, rob.target_pos)
                affected += 1
        return affected
