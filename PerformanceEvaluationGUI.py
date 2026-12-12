import random
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

try:
    import pygame
    HAS_PYGAME = True
except ImportError:
    pygame = None
    HAS_PYGAME = False

from RobotCoordinationExecution import WarehouseSimulation
from task1_environment import (
    CELL_CHARGER,
    CELL_FREE,
    CELL_OBSTACLE,
    CELL_SHELF,
    CELL_SLOW,
    CELL_STATION,
    WarehouseEnv,
)


def run_mapf_vs_astar_benchmark(
    grid,
    robot_starts: List[Tuple[int, int]],
    ticks: int = 150,
    seed: int = 7,
) -> Dict[str, Dict[str, float]]:
    """Compares Cooperative MAPF vs Independent A* on collisions, execution time, energy, and ACO savings."""
    results: Dict[str, Dict[str, float]] = {}

    for label, use_mapf in [("Cooperative_MAPF", True), ("Independent_AStar", False)]:
        random.seed(seed)

        env = WarehouseEnv(grid)
        for pos in robot_starts:
            env.add_robot(pos)

        sim = WarehouseSimulation(env, use_mapf=use_mapf, auto_spawn_rate=0.22)
        t0 = time.perf_counter()
        for _ in range(ticks):
            sim.step()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        total_delivered = env.on_time_deliveries + env.late_deliveries
        total_energy = sum(r.total_energy_used for r in env.robots)
        if sim.allocator.reports:
            avg_aco_savings = sum(rep.energy_saved_pct for rep in sim.allocator.reports) / len(sim.allocator.reports)
        else:
            avg_aco_savings = 0.0

        results[label] = {
            "collisions": env.collisions_count,
            "execution_time_ms": round(elapsed_ms, 2),
            "delivered_packages": total_delivered,
            "on_time_deliveries": env.on_time_deliveries,
            "late_deliveries": env.late_deliveries,
            "total_energy_used": round(total_energy, 2),
            "avg_aco_energy_saved_pct": round(avg_aco_savings, 2),
        }

    return results


class WarehouseGUI:
    """Interactive 3-panel dark-mode Pygame dashboard with live overlays, controls, and telemetry charts."""

    BG_DARK = (16, 20, 28)
    PANEL_BG = (24, 30, 42)
    BORDER = (46, 56, 76)
    TEXT_MAIN = (232, 238, 248)
    TEXT_MUTED = (145, 160, 185)
    ACCENT_CYAN = (56, 189, 248)
    ACCENT_GREEN = (52, 211, 153)
    ACCENT_AMBER = (251, 191, 36)
    ACCENT_RED = (248, 113, 113)
    ACCENT_PURPLE = (167, 139, 250)

    ROBOT_COLORS = [
        (56, 189, 248),
        (52, 211, 153),
        (251, 191, 36),
        (244, 114, 182),
        (167, 139, 250),
    ]

    def __init__(self, sim: WarehouseSimulation, benchmark_data: Optional[Dict[str, Dict[str, float]]] = None):
        if not HAS_PYGAME:
            raise RuntimeError("Pygame is not installed in this environment.")
        pygame.init()
        self.sim = sim
        self.benchmark_data = benchmark_data or {}

        self.width = 1380
        self.height = 820
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Warehouse Multi-Robot Routing & Energy Optimization (MAPF + NN + ACO)")

        self.font_title = pygame.font.SysFont("segoeui", 20, bold=True)
        self.font_hdr = pygame.font.SysFont("segoeui", 15, bold=True)
        self.font_body = pygame.font.SysFont("consolas", 13)
        self.font_small = pygame.font.SysFont("consolas", 11)

        self.left_rect = pygame.Rect(14, 14, 290, self.height - 28)
        self.center_rect = pygame.Rect(318, 14, 680, self.height - 28)
        self.right_rect = pygame.Rect(1012, 14, 354, self.height - 28)

        self.paused = False
        self.show_paths = True
        self.show_heatmap = True
        self.tick_interval_ms = 220
        self.last_step_time = pygame.time.get_ticks()
        self.buttons: Dict[str, pygame.Rect] = {}
        self.grid_origin = (0, 0)
        self.cell_size = 40

    def _draw_panel_box(self, rect, title: str) -> None:
        pygame.draw.rect(self.screen, self.PANEL_BG, rect, border_radius=10)
        pygame.draw.rect(self.screen, self.BORDER, rect, width=1, border_radius=10)
        lbl = self.font_hdr.render(title, True, self.ACCENT_CYAN)
        self.screen.blit(lbl, (rect.x + 14, rect.y + 12))
        pygame.draw.line(
            self.screen, self.BORDER, (rect.x + 12, rect.y + 38), (rect.right - 12, rect.y + 38), 1
        )

    def _draw_button(self, key: str, rect, text: str, active: bool = False, color=None) -> None:
        self.buttons[key] = rect
        fill = color if color else ((38, 72, 108) if active else (34, 42, 58))
        border = self.ACCENT_CYAN if active else self.BORDER
        pygame.draw.rect(self.screen, fill, rect, border_radius=6)
        pygame.draw.rect(self.screen, border, rect, width=1, border_radius=6)
        txt_surf = self.font_body.render(text, True, self.TEXT_MAIN)
        self.screen.blit(
            txt_surf,
            (rect.centerx - txt_surf.get_width() // 2, rect.centery - txt_surf.get_height() // 2),
        )

    def _render_left_panel(self) -> None:
        self._draw_panel_box(self.left_rect, "CONTROL & FLEET STATUS")
        x = self.left_rect.x + 14
        y = self.left_rect.y + 48
        w = self.left_rect.width - 28

        self._draw_button("pause", pygame.Rect(x, y, (w - 8) // 2, 32), "Resume" if self.paused else "Pause", self.paused)
        self._draw_button("step", pygame.Rect(x + (w + 8) // 2, y, (w - 8) // 2, 32), "Step +1", False)
        y += 40

        self._draw_button("rush", pygame.Rect(x, y, w, 34), "Spawn Rush Package", False, color=(135, 38, 52))
        y += 42

        self._draw_button("paths", pygame.Rect(x, y, (w - 8) // 2, 30), f"Paths: {'ON' if self.show_paths else 'OFF'}", self.show_paths)
        self._draw_button("heatmap", pygame.Rect(x + (w + 8) // 2, y, (w - 8) // 2, 30), f"Heat: {'ON' if self.show_heatmap else 'OFF'}", self.show_heatmap)
        y += 38

        mode_label = f"Search: {self.sim.coordinator.search_mode.upper()}"
        self._draw_button("search_mode", pygame.Rect(x, y, w, 30), mode_label, True)
        y += 38

        coord_label = f"Planner: {'MAPF' if self.sim.use_mapf else 'Indep. A*'}"
        self._draw_button("coord_mode", pygame.Rect(x, y, w, 30), coord_label, self.sim.use_mapf)
        y += 44

        hint = self.font_small.render("Click grid cell to toggle Obstacle (5)", True, self.TEXT_MUTED)
        self.screen.blit(hint, (x, y))
        y += 22

        hdr = self.font_hdr.render("ACTIVE ROBOTS (CAP=2)", True, self.TEXT_MAIN)
        self.screen.blit(hdr, (x, y))
        y += 24

        for rob in self.sim.env.robots:
            card = pygame.Rect(x, y, w, 82)
            pygame.draw.rect(self.screen, (30, 38, 52), card, border_radius=6)
            col = self.ROBOT_COLORS[rob.robot_id % len(self.ROBOT_COLORS)]
            pygame.draw.rect(self.screen, col, (x, y, 5, 82), border_radius=3)

            r_title = self.font_body.render(f"R{rob.robot_id} @ {rob.pos} [{rob.state}]", True, self.TEXT_MAIN)
            self.screen.blit(r_title, (x + 12, y + 6))

            cargo_str = f"Cargo: {len(rob.carrying)}/{rob.capacity} | Queue: {len(rob.assigned_queue)}"
            self.screen.blit(self.font_small.render(cargo_str, True, self.TEXT_MUTED), (x + 12, y + 26))

            bat_pct = rob.battery / rob.max_battery
            bar_bg = pygame.Rect(x + 12, y + 48, w - 24, 12)
            pygame.draw.rect(self.screen, (18, 22, 30), bar_bg, border_radius=4)
            bat_col = self.ACCENT_GREEN if bat_pct > 0.45 else (self.ACCENT_AMBER if bat_pct > 0.24 else self.ACCENT_RED)
            pygame.draw.rect(self.screen, bat_col, (x + 12, y + 48, int((w - 24) * bat_pct), 12), border_radius=4)
            bat_txt = self.font_small.render(f"Battery: {rob.battery:4.1f}%  Energy: {rob.total_energy_used:5.1f}", True, self.TEXT_MAIN)
            self.screen.blit(bat_txt, (x + 12, y + 63))
            y += 90

    def _render_center_grid(self) -> None:
        self._draw_panel_box(
            self.center_rect,
            f"LIVE WAREHOUSE SIMULATION  |  TICK: {self.sim.env.tick}  |  COLLISIONS: {self.sim.env.collisions_count}",
        )
        env = self.sim.env
        avail_w = self.center_rect.width - 40
        avail_h = self.center_rect.height - 95
        self.cell_size = min(avail_w // env.cols, avail_h // env.rows)
        grid_w = self.cell_size * env.cols
        grid_h = self.cell_size * env.rows
        gx = self.center_rect.x + (self.center_rect.width - grid_w) // 2
        gy = self.center_rect.y + 52
        self.grid_origin = (gx, gy)

        heatmap = self.sim.forecaster.heatmap

        for r in range(env.rows):
            for c in range(env.cols):
                cell_rect = pygame.Rect(gx + c * self.cell_size, gy + r * self.cell_size, self.cell_size, self.cell_size)
                val = env.grid[r][c]

                if val == CELL_SHELF:
                    base_col = (52, 62, 82)
                elif val == CELL_STATION:
                    base_col = (26, 98, 76)
                elif val == CELL_CHARGER:
                    base_col = (118, 86, 24)
                elif val == CELL_SLOW:
                    base_col = (68, 54, 88)
                elif val == CELL_OBSTACLE:
                    base_col = (155, 42, 54)
                else:
                    base_col = (28, 34, 46)

                if self.show_heatmap and val in (CELL_FREE, CELL_SLOW):
                    h_val = float(heatmap[r][c])
                    if h_val > 0.08:
                        base_col = (
                            min(255, int(base_col[0] + h_val * 145)),
                            max(0, int(base_col[1] - h_val * 12)),
                            max(0, int(base_col[2] - h_val * 20)),
                        )

                pygame.draw.rect(self.screen, base_col, cell_rect)
                pygame.draw.rect(self.screen, (40, 48, 64), cell_rect, 1)

                tag = ""
                if val == CELL_STATION:
                    tag = "DROP"
                elif val == CELL_CHARGER:
                    tag = "CHG"
                elif val == CELL_SLOW:
                    tag = "SLOW"
                elif val == CELL_OBSTACLE:
                    tag = "OBS"
                if tag:
                    lbl = self.font_small.render(tag, True, self.TEXT_MAIN)
                    self.screen.blit(lbl, (cell_rect.centerx - lbl.get_width() // 2, cell_rect.centery - lbl.get_height() // 2))

        if self.show_paths:
            for rob in env.robots:
                if len(rob.path) > 1:
                    col = self.ROBOT_COLORS[rob.robot_id % len(self.ROBOT_COLORS)]
                    pts = [
                        (gx + c * self.cell_size + self.cell_size // 2, gy + r * self.cell_size + self.cell_size // 2)
                        for (r, c) in rob.path
                    ]
                    pygame.draw.lines(self.screen, col, False, pts, 3)

        for pkg in env.packages:
            if pkg.status in ("pending", "assigned"):
                pr, pc = pkg.pickup
                cx = gx + pc * self.cell_size + self.cell_size // 2
                cy = gy + pr * self.cell_size + self.cell_size // 2
                pkg_col = self.ACCENT_RED if pkg.rush else self.ACCENT_AMBER
                pygame.draw.rect(self.screen, pkg_col, (cx - 8, cy - 8, 16, 16), border_radius=3)
                if pkg.rush:
                    pygame.draw.rect(self.screen, (255, 255, 255), (cx - 10, cy - 10, 20, 20), 1, border_radius=4)

        for rob in env.robots:
            rr, rc = rob.pos
            cx = gx + rc * self.cell_size + self.cell_size // 2
            cy = gy + rr * self.cell_size + self.cell_size // 2
            col = self.ROBOT_COLORS[rob.robot_id % len(self.ROBOT_COLORS)]
            radius = max(11, self.cell_size // 3)
            pygame.draw.circle(self.screen, col, (cx, cy), radius)
            pygame.draw.circle(self.screen, (15, 20, 28), (cx, cy), radius, 2)

            hx = cx + int(rob.heading[1] * (radius - 3))
            hy = cy + int(rob.heading[0] * (radius - 3))
            pygame.draw.circle(self.screen, (255, 255, 255), (hx, hy), 3)

            r_lbl = self.font_small.render(f"R{rob.robot_id}", True, (12, 16, 22))
            self.screen.blit(r_lbl, (cx - r_lbl.get_width() // 2, cy - r_lbl.get_height() // 2))

        ly = gy + grid_h + 10
        legend_items = [
            ((52, 62, 82), "1:Shelf"),
            ((26, 98, 76), "2:Dropoff"),
            ((118, 86, 24), "3:Charger"),
            ((68, 54, 88), "4:Slow Aisle"),
            ((155, 42, 54), "5:Obstacle"),
            (self.ACCENT_RED, "Rush Pkg"),
        ]
        lx = gx
        for col, text in legend_items:
            pygame.draw.rect(self.screen, col, (lx, ly + 2, 12, 12), border_radius=2)
            t_surf = self.font_small.render(text, True, self.TEXT_MUTED)
            self.screen.blit(t_surf, (lx + 16, ly))
            lx += 16 + t_surf.get_width() + 14

    def _draw_sparkline(self, rect, title: str, data: deque, color) -> None:
        pygame.draw.rect(self.screen, (30, 38, 52), rect, border_radius=6)
        pygame.draw.rect(self.screen, self.BORDER, rect, 1, border_radius=6)
        val_str = f"{data[-1]:.1f}" if data else "0.0"
        self.screen.blit(self.font_small.render(f"{title}: {val_str}", True, self.TEXT_MAIN), (rect.x + 8, rect.y + 6))

        if len(data) >= 2:
            vals = list(data)
            v_min, v_max = min(vals), max(vals)
            span = max(1e-5, v_max - v_min)
            pts = []
            plot_w = rect.width - 16
            plot_h = rect.height - 30
            for idx, v in enumerate(vals):
                px = rect.x + 8 + int((idx / (len(vals) - 1)) * plot_w)
                py = rect.bottom - 8 - int(((v - v_min) / span) * plot_h)
                pts.append((px, py))
            pygame.draw.lines(self.screen, color, False, pts, 2)

    def _render_right_panel(self) -> None:
        self._draw_panel_box(self.right_rect, "TELEMETRY, ACO & BENCHMARK")
        x = self.right_rect.x + 14
        y = self.right_rect.y + 48
        w = self.right_rect.width - 28

        env = self.sim.env
        pending_cnt = sum(1 for p in env.packages if p.status in ("pending", "assigned", "picked_up"))
        stats = [
            f"On-Time Deliveries : {env.on_time_deliveries}",
            f"Late Rush/Std      : {env.late_deliveries}",
            f"Active In-Flight   : {pending_cnt}",
            f"NN Forecast Loss   : {self.sim.forecaster.loss_history[-1]:.4f}" if self.sim.forecaster.loss_history else "NN Forecast Loss   : warming up",
        ]
        for line in stats:
            self.screen.blit(self.font_body.render(line, True, self.TEXT_MAIN), (x, y))
            y += 20
        y += 8

        aco_box = pygame.Rect(x, y, w, 92)
        pygame.draw.rect(self.screen, (30, 38, 52), aco_box, border_radius=6)
        pygame.draw.rect(self.screen, self.ACCENT_GREEN, aco_box, 1, border_radius=6)
        self.screen.blit(self.font_hdr.render("ACO ORDER ASSIGNMENT REPORT", True, self.ACCENT_GREEN), (x + 10, y + 6))

        rep = self.sim.last_aco_report
        if rep:
            lines = [
                f"Tick #{rep.tick} | Batches: {rep.assigned_pairs}",
                f"ACO Est. Energy : {rep.aco_estimated_energy:.1f} units",
                f"Greedy Baseline : {rep.greedy_baseline_energy:.1f} units",
                f"Energy Saved    : {rep.energy_saved_pct:.1f}%",
            ]
        else:
            lines = ["Waiting for package batch...", "", "", ""]
        for idx, l in enumerate(lines):
            self.screen.blit(self.font_small.render(l, True, self.TEXT_MAIN), (x + 10, y + 26 + idx * 15))
        y += 104

        self._draw_sparkline(pygame.Rect(x, y, w, 95), "Cumulative Fleet Energy", self.sim.energy_history, self.ACCENT_AMBER)
        y += 105
        self._draw_sparkline(pygame.Rect(x, y, w, 95), "Completed Deliveries", self.sim.throughput_history, self.ACCENT_CYAN)
        y += 108

        bench_box = pygame.Rect(x, y, w, 195)
        pygame.draw.rect(self.screen, (30, 38, 52), bench_box, border_radius=6)
        pygame.draw.rect(self.screen, self.ACCENT_PURPLE, bench_box, 1, border_radius=6)
        self.screen.blit(self.font_hdr.render("MAPF vs INDEPENDENT A* BENCHMARK", True, self.ACCENT_PURPLE), (x + 10, y + 8))

        if self.benchmark_data:
            m = self.benchmark_data.get("Cooperative_MAPF", {})
            a = self.benchmark_data.get("Independent_AStar", {})
            rows_txt = [
                ("Metric", "MAPF", "Indep A*"),
                ("Collisions", str(m.get("collisions", 0)), str(a.get("collisions", 0))),
                ("Exec Time (ms)", str(m.get("execution_time_ms", 0)), str(a.get("execution_time_ms", 0))),
                ("Delivered", str(m.get("delivered_packages", 0)), str(a.get("delivered_packages", 0))),
                ("On-Time", str(m.get("on_time_deliveries", 0)), str(a.get("on_time_deliveries", 0))),
                ("Total Energy", str(m.get("total_energy_used", 0)), str(a.get("total_energy_used", 0))),
                ("ACO Save %", f"{m.get('avg_aco_energy_saved_pct', 0)}%", f"{a.get('avg_aco_energy_saved_pct', 0)}%"),
            ]
            for r_i, (c1, c2, c3) in enumerate(rows_txt):
                ry = y + 34 + r_i * 21
                col = self.ACCENT_CYAN if r_i == 0 else self.TEXT_MAIN
                self.screen.blit(self.font_small.render(f"{c1:<15} {c2:>8} {c3:>9}", True, col), (x + 10, ry))
        else:
            self.screen.blit(self.font_small.render("Run benchmark suite to populate.", True, self.TEXT_MUTED), (x + 10, y + 38))

    def _handle_click(self, pos: Tuple[int, int]) -> None:
        for key, rect in self.buttons.items():
            if rect.collidepoint(pos):
                if key == "pause":
                    self.paused = not self.paused
                elif key == "step":
                    self.sim.step()
                elif key == "rush":
                    self.sim.trigger_rush_package()
                elif key == "paths":
                    self.show_paths = not self.show_paths
                elif key == "heatmap":
                    self.show_heatmap = not self.show_heatmap
                elif key == "search_mode":
                    modes = ["astar", "weighted_astar", "ucs"]
                    idx = (modes.index(self.sim.coordinator.search_mode) + 1) % len(modes)
                    self.sim.coordinator.search_mode = modes[idx]
                    self.sim.coordinator.replan_all_active(force_all=True)
                elif key == "coord_mode":
                    self.sim.use_mapf = not self.sim.use_mapf
                    if self.sim.use_mapf:
                        self.sim.coordinator.replan_all_active(force_all=True)
                return

        gx, gy = self.grid_origin
        env = self.sim.env
        c = (pos[0] - gx) // self.cell_size
        r = (pos[1] - gy) // self.cell_size
        if 0 <= r < env.rows and 0 <= c < env.cols:
            if env.grid[r][c] == CELL_OBSTACLE:
                env.remove_obstacle(r, c)
            else:
                self.sim.trigger_obstacle(r, c)

    def run(self, max_frames: Optional[int] = None) -> None:
        clock = pygame.time.Clock()
        frames = 0
        running = True

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self._handle_click(event.pos)

            now = pygame.time.get_ticks()
            if not self.paused and (now - self.last_step_time) >= self.tick_interval_ms:
                self.sim.step()
                self.last_step_time = now

            self.screen.fill(self.BG_DARK)
            self._render_left_panel()
            self._render_center_grid()
            self._render_right_panel()
            pygame.display.flip()

            clock.tick(60)
            frames += 1
            if max_frames is not None and frames >= max_frames:
                running = False

        pygame.quit()
