import pygame
from PerformanceEvaluationGUI import WarehouseGUI, run_mapf_vs_astar_benchmark
from RobotCoordinationExecution import WarehouseSimulation
from task1_environment import WarehouseEnv


def create_grid() -> list[list[int]]:
    return [
        [3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 4, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 2],
    ]


def create_simulation() -> WarehouseSimulation:
    env = WarehouseEnv(create_grid())
    for pos in [(0, 1), (1, 0), (1, 1), (2, 0), (0, 9)]:
        env.add_robot(pos)
    return WarehouseSimulation(env, use_mapf=True, auto_spawn_rate=0.22)


def main() -> None:
    grid = create_grid()
    robot_starts = [(0, 1), (1, 0), (1, 1), (2, 0), (0, 9)]
    benchmark_data = run_mapf_vs_astar_benchmark(
        grid,
        robot_starts,
        ticks=150,
        seed=7,
    )
    WarehouseGUI(create_simulation(), benchmark_data=benchmark_data).run()


if __name__ == "__main__":
    main()
