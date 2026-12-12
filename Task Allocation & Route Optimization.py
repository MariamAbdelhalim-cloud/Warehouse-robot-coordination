import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

from independent_astar import IndependentAStarPlanner
from task1_environment import Package, Robot, WarehouseEnv


@dataclass
class AssignmentReport:
    tick: int
    assigned_pairs: List[Tuple[int, List[int]]]
    aco_estimated_energy: float
    greedy_baseline_energy: float
    energy_saved_pct: float


class ACOTaskAllocator:
    """Ant Colony Optimization allocator supporting multi-package batching (capacity=2) and energy reports."""

    def __init__(
        self,
        env: WarehouseEnv,
        planner: IndependentAStarPlanner,
        n_ants: int = 14,
        n_iters: int = 18,
        alpha: float = 1.1,
        beta: float = 2.4,
        evaporation: float = 0.25,
    ):
        self.env = env
        self.planner = planner
        self.n_ants = n_ants
        self.n_iters = n_iters
        self.alpha = alpha
        self.beta = beta
        self.evaporation = evaporation
        self.reports: List[AssignmentReport] = []

    def _estimate_energy(self, robot: Robot, batch: List[Package]) -> float:
        curr = robot.pos
        carrying = len(robot.carrying)
        total_energy = 0.0
        elapsed_ticks = 0.0

        for pkg in batch:
            d_pick = self.planner.manhattan(curr, pkg.pickup)
            drain_rate = 0.45 + 0.20 * carrying
            total_energy += d_pick * drain_rate
            elapsed_ticks += d_pick
            curr = pkg.pickup
            carrying += 1

        for pkg in batch:
            d_drop = self.planner.manhattan(curr, pkg.dropoff)
            drain_rate = 0.45 + 0.20 * carrying
            total_energy += d_drop * drain_rate
            elapsed_ticks += d_drop
            curr = pkg.dropoff
            carrying = max(0, carrying - 1)

            predicted_arrival = self.env.tick + elapsed_ticks
            if predicted_arrival > pkg.deadline:
                total_energy += (predicted_arrival - pkg.deadline) * (2.5 if pkg.rush else 0.8)
            elif pkg.rush:
                total_energy -= 1.5

        if robot.battery - total_energy < 22.0:
            total_energy += 60.0

        return max(0.5, total_energy)

    def _build_candidate_batches(self, pending: List[Package]) -> List[List[Package]]:
        sorted_pkgs = sorted(pending, key=lambda p: (not p.rush, p.deadline))
        batches: List[List[Package]] = [[p] for p in sorted_pkgs]

        limit = min(len(sorted_pkgs), 8)
        for i in range(limit):
            for j in range(i + 1, limit):
                p1, p2 = sorted_pkgs[i], sorted_pkgs[j]
                pick_dist = self.planner.manhattan(p1.pickup, p2.pickup)
                drop_dist = self.planner.manhattan(p1.dropoff, p2.dropoff)
                if pick_dist <= 6 and drop_dist <= 6:
                    batches.append([p1, p2])
        return batches

    def _greedy_baseline_cost(self, available_robots: List[Robot], pending: List[Package]) -> float:
        total = 0.0
        sim_pos = {r.robot_id: r.pos for r in available_robots}
        for pkg in pending:
            best_r = min(
                available_robots,
                key=lambda r: self.planner.manhattan(sim_pos[r.robot_id], pkg.pickup),
            )
            d1 = self.planner.manhattan(sim_pos[best_r.robot_id], pkg.pickup)
            d2 = self.planner.manhattan(pkg.pickup, pkg.dropoff)
            total += d1 * 0.45 + d2 * 0.65
            sim_pos[best_r.robot_id] = pkg.dropoff
        return max(1.0, total)

    def allocate(self) -> Optional[AssignmentReport]:
        pending = [p for p in self.env.packages if p.status == "pending"]
        available_robots = [
            r
            for r in self.env.robots
            if r.state in ("idle", "repositioning")
            and r.battery > 26.0
            and (len(r.carrying) + len(r.assigned_queue)) < r.capacity
        ]

        if not pending or not available_robots:
            return None

        batches = self._build_candidate_batches(pending)
        n_r = len(available_robots)
        n_b = len(batches)

        pheromone = [[1.0 for _ in range(n_b)] for _ in range(n_r)]
        heuristic = [[0.0 for _ in range(n_b)] for _ in range(n_r)]
        cost_matrix = [[0.0 for _ in range(n_b)] for _ in range(n_r)]

        for i, rob in enumerate(available_robots):
            for j, batch in enumerate(batches):
                if len(rob.carrying) + len(batch) > rob.capacity:
                    cost_matrix[i][j] = 1e6
                    heuristic[i][j] = 1e-6
                else:
                    c = self._estimate_energy(rob, batch)
                    cost_matrix[i][j] = c
                    heuristic[i][j] = (len(batch) ** 1.35) / c

        best_solution: List[Tuple[int, int]] = []
        best_cost = float("inf")

        for _ in range(self.n_iters):
            iter_solutions = []
            for _ in range(self.n_ants):
                covered_pkgs = set()
                sol = []
                total_cost = 0.0

                robot_order = list(range(n_r))
                random.shuffle(robot_order)

                for r_idx in robot_order:
                    valid_b = [
                        b_idx
                        for b_idx in range(n_b)
                        if cost_matrix[r_idx][b_idx] < 1e5
                        and all(p.pkg_id not in covered_pkgs for p in batches[b_idx])
                    ]
                    if not valid_b:
                        continue

                    weights = []
                    for b_idx in valid_b:
                        tau = pheromone[r_idx][b_idx] ** self.alpha
                        eta = heuristic[r_idx][b_idx] ** self.beta
                        weights.append(tau * eta)

                    w_sum = sum(weights)
                    if w_sum <= 0:
                        chosen_b = random.choice(valid_b)
                    else:
                        probs = [w / w_sum for w in weights]
                        chosen_b = random.choices(valid_b, weights=probs, k=1)[0]

                    for p in batches[chosen_b]:
                        covered_pkgs.add(p.pkg_id)
                    sol.append((r_idx, chosen_b))
                    total_cost += cost_matrix[r_idx][chosen_b]

                uncovered_count = len(pending) - len(covered_pkgs)
                score = total_cost + uncovered_count * 35.0
                iter_solutions.append((score, total_cost, sol))

                if score < best_cost and sol:
                    best_cost = score
                    best_solution = sol

            keep = 1.0 - self.evaporation
            for i in range(n_r):
                for j in range(n_b):
                    pheromone[i][j] *= keep

            for score, _, sol in iter_solutions:
                deposit = 10.0 / max(1.0, score)
                for r_idx, b_idx in sol:
                    pheromone[r_idx][b_idx] += deposit

        if not best_solution:
            return None

        assigned_summary = []
        aco_energy_total = 0.0
        assigned_pkgs_all = []

        for r_idx, b_idx in best_solution:
            rob = available_robots[r_idx]
            batch = batches[b_idx]
            aco_energy_total += cost_matrix[r_idx][b_idx]
            pkg_ids = []
            for pkg in batch:
                pkg.status = "assigned"
                pkg.assigned_robot = rob.robot_id
                rob.assigned_queue.append(pkg)
                pkg_ids.append(pkg.pkg_id)
                assigned_pkgs_all.append(pkg)
            assigned_summary.append((rob.robot_id, pkg_ids))

        greedy_energy = self._greedy_baseline_cost(available_robots, assigned_pkgs_all)
        saved_pct = max(0.0, ((greedy_energy - aco_energy_total) / greedy_energy) * 100.0)

        report = AssignmentReport(
            tick=self.env.tick,
            assigned_pairs=assigned_summary,
            aco_estimated_energy=round(aco_energy_total, 2),
            greedy_baseline_energy=round(greedy_energy, 2),
            energy_saved_pct=round(saved_pct, 1),
        )
        self.reports.append(report)
        return report
