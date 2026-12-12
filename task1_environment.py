import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False


CELL_FREE = 0
CELL_SHELF = 1
CELL_STATION = 2
CELL_CHARGER = 3
CELL_SLOW = 4
CELL_OBSTACLE = 5


@dataclass
class Package:
    pkg_id: int
    pickup: Tuple[int, int]
    dropoff: Tuple[int, int]
    created_tick: int
    deadline: int
    rush: bool = False
    status: str = "pending"
    assigned_robot: Optional[int] = None
    delivered_tick: Optional[int] = None


@dataclass
class Robot:
    robot_id: int
    pos: Tuple[int, int]
    heading: Tuple[int, int] = (0, 1)
    battery: float = 100.0
    max_battery: float = 100.0
    capacity: int = 2
    carrying: List[Package] = field(default_factory=list)
    assigned_queue: List[Package] = field(default_factory=list)
    path: List[Tuple[int, int]] = field(default_factory=list)
    state: str = "idle"
    wait_ticks_remaining: int = 0
    total_distance: int = 0
    total_energy_used: float = 0.0
    target_pos: Optional[Tuple[int, int]] = None


class WarehouseEnv:
    def __init__(self, grid):
        if HAS_NUMPY and isinstance(grid, np.ndarray):
            self.grid: List[List[int]] = grid.astype(int).tolist()
        else:
            self.grid = [[int(val) for val in row] for row in grid]

        self.rows = len(self.grid)
        self.cols = len(self.grid[0]) if self.rows > 0 else 0
        self.tick = 0
        self.robots: List[Robot] = []
        self.packages: List[Package] = []
        self.next_pkg_id = 1

        self.delivery_stations = self._find_cells(CELL_STATION)
        self.charging_docks = self._find_cells(CELL_CHARGER)
        self.shelf_adjacent_pickups = self._compute_pickup_spots()

        self.collisions_count = 0
        self.late_deliveries = 0
        self.on_time_deliveries = 0
        self.dynamic_obstacles: List[Tuple[int, int]] = []

    def _find_cells(self, cell_type: int) -> List[Tuple[int, int]]:
        coords = []
        for r in range(self.rows):
            for c in range(self.cols):
                if self.grid[r][c] == cell_type:
                    coords.append((r, c))
        return coords

    def _compute_pickup_spots(self) -> List[Tuple[int, int]]:
        spots = set()
        for r in range(self.rows):
            for c in range(self.cols):
                if self.grid[r][c] == CELL_SHELF:
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.rows and 0 <= nc < self.cols:
                            if self.grid[nr][nc] in (CELL_FREE, CELL_SLOW):
                                spots.add((nr, nc))
        return sorted(list(spots))

    def is_walkable(self, r: int, c: int) -> bool:
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return False
        return self.grid[r][c] not in (CELL_SHELF, CELL_OBSTACLE)

    def get_step_cost(self, r: int, c: int) -> float:
        if self.grid[r][c] == CELL_SLOW:
            return 2.5
        return 1.0

    def get_dwell_ticks(self, r: int, c: int) -> int:
        return 1 if self.grid[r][c] == CELL_SLOW else 0

    def add_robot(self, pos: Tuple[int, int], battery: float = 100.0) -> Robot:
        rid = len(self.robots)
        robot = Robot(robot_id=rid, pos=pos, battery=battery)
        self.robots.append(robot)
        return robot

    def spawn_package(
        self,
        pickup: Optional[Tuple[int, int]] = None,
        dropoff: Optional[Tuple[int, int]] = None,
        rush: bool = False,
    ) -> Package:
        if pickup is None:
            valid_pickups = [p for p in self.shelf_adjacent_pickups if self.is_walkable(*p)]
            pickup = random.choice(valid_pickups) if valid_pickups else (0, 0)
        if dropoff is None:
            dropoff = random.choice(self.delivery_stations) if self.delivery_stations else (self.rows - 1, self.cols - 1)

        dist = abs(pickup[0] - dropoff[0]) + abs(pickup[1] - dropoff[1])
        slack = 18 if rush else 45
        deadline = self.tick + dist * 2 + slack

        pkg = Package(
            pkg_id=self.next_pkg_id,
            pickup=pickup,
            dropoff=dropoff,
            created_tick=self.tick,
            deadline=deadline,
            rush=rush,
        )
        self.next_pkg_id += 1
        self.packages.append(pkg)
        return pkg

    def place_obstacle(self, r: int, c: int) -> bool:
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return False
        if self.grid[r][c] not in (CELL_FREE, CELL_SLOW):
            return False
        for rob in self.robots:
            if rob.pos == (r, c):
                return False
        self.grid[r][c] = CELL_OBSTACLE
        self.dynamic_obstacles.append((r, c))
        if (r, c) in self.shelf_adjacent_pickups:
            self.shelf_adjacent_pickups.remove((r, c))
        return True

    def remove_obstacle(self, r: int, c: int) -> bool:
        if (r, c) in self.dynamic_obstacles:
            self.grid[r][c] = CELL_FREE
            self.dynamic_obstacles.remove((r, c))
            self.shelf_adjacent_pickups = self._compute_pickup_spots()
            return True
        return False
