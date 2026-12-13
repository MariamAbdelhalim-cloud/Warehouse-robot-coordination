import random
from collections import deque
from typing import Dict, Optional, Tuple

from MultiAgentPathfindingMAPF import MAPFCoordinator, SpaceTimePathfinder
from PackageArrivalForecasting import DemandForecasterNN
from task1_environment import CELL_SLOW, Package, Robot, WarehouseEnv
from TaskAllocationRouteOptimization import ACOTaskAllocator, AssignmentReport


class WarehouseSimulation:
    """Coordinates fleet execution, battery/charging management, ML pre-positioning, ACO, and MAPF."""

    def __init__(self, env: WarehouseEnv, use_mapf: bool = True, auto_spawn_rate: float = 0.16):
        self.env = env
        self.use_mapf = use_mapf
        self.auto_spawn_rate = auto_spawn_rate

        self.planner = SpaceTimePathfinder(env)
        self.coordinator = MAPFCoordinator(env, self.planner)
        self.forecaster = DemandForecasterNN(env.rows, env.cols)
        self.allocator = ACOTaskAllocator(env, self.planner)

        self.energy_history: deque = deque(maxlen=120)
        self.throughput_history: deque = deque(maxlen=120)
        self.collision_history: deque = deque(maxlen=120)
        self.last_aco_report: Optional[AssignmentReport] = None

    def _nearest_charger(self, pos: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        if not self.env.charging_docks:
            return None
        reserved_chargers = {
            r.target_pos for r in self.env.robots if r.state in ("moving_to_charge", "charging")
        }
        candidates = [d for d in self.env.charging_docks if d not in reserved_chargers]
        pool = candidates if candidates else self.env.charging_docks
        return min(pool, key=lambda d: self.planner.manhattan(pos, d))

    def _route_robot(self, robot: Robot, goal: Tuple[int, int]) -> None:
        robot.target_pos = goal
        if self.use_mapf:
            self.coordinator.plan_for_robot(robot, goal)
        else:
            robot.path = self.planner.plan_static(
                robot.pos,
                goal,
                init_heading=robot.heading,
                mode=self.coordinator.search_mode,
                turn_penalty=self.coordinator.turn_penalty,
            )

    def _update_robot_missions(self) -> None:
        hotspots = self.forecaster.get_top_hotspot_aisles(self.env, k=len(self.env.robots))
        hotspot_idx = 0

        for rob in self.env.robots:
            if rob.state == "charging":
                rob.battery = min(rob.max_battery, rob.battery + 6.5)
                if rob.battery >= 95.0:
                    rob.state = "idle"
                    rob.target_pos = None
                continue

            if rob.battery <= 24.0 and rob.state != "moving_to_charge":
                charger = self._nearest_charger(rob.pos)
                if charger is not None:
                    rob.state = "moving_to_charge"
                    self._route_robot(rob, charger)
                    continue

            if rob.state == "moving_to_charge" and rob.pos in self.env.charging_docks:
                rob.state = "charging"
                rob.path = [rob.pos]
                continue

            if rob.assigned_queue and rob.pos == rob.assigned_queue[0].pickup:
                while rob.assigned_queue and rob.pos == rob.assigned_queue[0].pickup and len(rob.carrying) < rob.capacity:
                    pkg = rob.assigned_queue.pop(0)
                    pkg.status = "picked_up"
                    rob.carrying.append(pkg)

            if rob.carrying:
                delivered_now = [p for p in rob.carrying if p.dropoff == rob.pos]
                for pkg in delivered_now:
                    pkg.status = "delivered"
                    pkg.delivered_tick = self.env.tick
                    rob.carrying.remove(pkg)
                    if self.env.tick <= pkg.deadline:
                        self.env.on_time_deliveries += 1
                    else:
                        self.env.late_deliveries += 1

            if rob.state == "moving_to_charge":
                if len(rob.path) <= 1 and rob.target_pos:
                    self._route_robot(rob, rob.target_pos)
            elif rob.assigned_queue:
                next_pick = rob.assigned_queue[0].pickup
                if rob.state != "moving_to_pickup" or rob.target_pos != next_pick or len(rob.path) <= 1:
                    rob.state = "moving_to_pickup"
                    self._route_robot(rob, next_pick)
            elif rob.carrying:
                rob.carrying.sort(key=lambda p: (not p.rush, self.planner.manhattan(rob.pos, p.dropoff)))
                next_drop = rob.carrying[0].dropoff
                if rob.state != "delivering" or rob.target_pos != next_drop or len(rob.path) <= 1:
                    rob.state = "delivering"
                    self._route_robot(rob, next_drop)
            else:
                if hotspot_idx < len(hotspots) and rob.battery > 40.0:
                    spot = hotspots[hotspot_idx]
                    hotspot_idx += 1
                    if self.planner.manhattan(rob.pos, spot) > 1:
                        if rob.state != "repositioning" or rob.target_pos != spot or len(rob.path) <= 1:
                            rob.state = "repositioning"
                            self._route_robot(rob, spot)
                    else:
                        rob.state = "idle"
                        rob.path = [rob.pos]
                else:
                    rob.state = "idle"
                    rob.path = [rob.pos]

    def _execute_movements(self) -> None:
        proposed_positions: Dict[int, Tuple[int, int]] = {}
        prev_positions: Dict[int, Tuple[int, int]] = {r.robot_id: r.pos for r in self.env.robots}

        for rob in self.env.robots:
            if len(rob.path) > 1:
                next_pos = rob.path[1]
                if self.env.is_walkable(*next_pos):
                    proposed_positions[rob.robot_id] = next_pos
                    rob.path.pop(0)
                else:
                    proposed_positions[rob.robot_id] = rob.pos
            else:
                proposed_positions[rob.robot_id] = rob.pos

        robot_ids = list(proposed_positions.keys())
        for i in range(len(robot_ids)):
            for j in range(i + 1, len(robot_ids)):
                r1, r2 = robot_ids[i], robot_ids[j]
                p1, p2 = proposed_positions[r1], proposed_positions[r2]
                if p1 == p2:
                    self.env.collisions_count += 1
                elif p1 == prev_positions[r2] and p2 == prev_positions[r1]:
                    self.env.collisions_count += 1

        for rob in self.env.robots:
            new_pos = proposed_positions[rob.robot_id]
            dr = new_pos[0] - rob.pos[0]
            dc = new_pos[1] - rob.pos[1]
            if (dr, dc) != (0, 0):
                rob.heading = (dr, dc)
                rob.total_distance += 1
                load_multiplier = 1.0 + 0.45 * len(rob.carrying)
                slow_multiplier = 1.35 if self.env.grid[new_pos[0]][new_pos[1]] == CELL_SLOW else 1.0
                drain = 0.42 * load_multiplier * slow_multiplier
            else:
                drain = 0.05

            rob.pos = new_pos
            rob.battery = max(0.0, rob.battery - drain)
            rob.total_energy_used += drain

    def trigger_obstacle(self, r: int, c: int) -> bool:
        if self.env.place_obstacle(r, c):
            if self.use_mapf:
                self.coordinator.handle_dynamic_obstacle(r, c)
            else:
                for rob in self.env.robots:
                    if (r, c) in rob.path and rob.target_pos:
                        self._route_robot(rob, rob.target_pos)
            return True
        return False

    def trigger_rush_package(self) -> Package:
        pkg = self.env.spawn_package(rush=True)
        active = sum(1 for p in self.env.packages if p.status != "delivered")
        self.forecaster.record_arrival(self.env.tick, pkg.pickup, True, active)
        report = self.allocator.allocate()
        if report:
            self.last_aco_report = report
        return pkg

    def step(self) -> None:
        self.env.tick += 1

        if random.random() < self.auto_spawn_rate:
            is_rush = random.random() < 0.22
            pkg = self.env.spawn_package(rush=is_rush)
            active = sum(1 for p in self.env.packages if p.status != "delivered")
            self.forecaster.record_arrival(self.env.tick, pkg.pickup, is_rush, active)

        self.forecaster.update_heatmap(self.env)
        if self.env.tick % 2 == 1:
            report = self.allocator.allocate()
            if report:
                self.last_aco_report = report

        self._update_robot_missions()
        if self.use_mapf:
            self.coordinator.replan_all_active(force_all=True)
        self._execute_movements()

        total_energy = sum(r.total_energy_used for r in self.env.robots)
        delivered = self.env.on_time_deliveries + self.env.late_deliveries
        self.energy_history.append(total_energy)
        self.throughput_history.append(delivered)
        self.collision_history.append(self.env.collisions_count)
