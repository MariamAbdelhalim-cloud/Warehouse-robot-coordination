from PerformanceEvaluationGUI import WarehouseGUI
from RobotCoordinationExecution import WarehouseSimulation
from task1_environment import WarehouseEnv

grid = [
    [3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 2],
                                        ]

                                        env = WarehouseEnv(grid)
                                        env.add_robot((0, 1))
                                        env.add_robot((1, 0))

                                        simulation = WarehouseSimulation(
                                            env,
                                                use_mapf=True,
                                                    auto_spawn_rate=0.22,
                                                    )

                                                    WarehouseGUI(simulation).run()