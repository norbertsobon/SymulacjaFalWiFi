import numpy as np
from typing import List
from src.models import Wall, Router
from src.constants import SPEED_OF_LIGHT


class SignalEngine:
    @staticmethod
    def calculate_fspl(distances: np.ndarray, frequency: float) -> np.ndarray:
        """
        Calculate Free Space Path Loss (FSPL).
        FSPL(dB) = 20log10(d) + 20log10(f) + 20log10(4π/c)
        """
        # Prevent log(0)
        dist_safe = np.maximum(distances, 0.01)

        fspl = (20 * np.log10(dist_safe) +
                20 * np.log10(frequency) +
                20 * np.log10(4 * np.pi / SPEED_OF_LIGHT))
        return fspl

    @staticmethod
    def compute_heatmap(width: float, height: float, resolution: float,
                        router: Router, walls: List[Wall]) -> np.ndarray:
        """
        Generates the RSSI grid using vectorized intersection checks.
        """
        # 1. Generate Grid Coordinates
        cols = int(width / resolution)
        rows = int(height / resolution)

        x = np.linspace(0, width, cols)
        y = np.linspace(0, height, rows)
        xv, yv = np.meshgrid(x, y)

        # 2. Router Position
        rx, ry = router.location.x, router.location.y

        # 3. Calculate Euclidean Distance Matrix
        distances = np.sqrt((xv - rx) ** 2 + (yv - ry) ** 2)

        # 4. Base FSPL Loss
        fspl = SignalEngine.calculate_fspl(distances, router.frequency)

        # 5. Wall Attenuation (Vectorized Ray Casting)
        # We check intersection of Segment(Router -> GridPoint) against all Walls
        wall_loss_grid = np.zeros_like(distances)

        if walls:
            # Flatten grid points for vectorization
            # Shape: (N, 2) where N is total pixels
            flat_x = xv.flatten()
            flat_y = yv.flatten()
            points = np.vstack((flat_x, flat_y)).T
            router_pos = np.array([rx, ry])

            total_attenuation = np.zeros(len(points))

            for wall in walls:
                # Wall Segment
                w_start = np.array([wall.start.x, wall.start.y])
                w_end = np.array([wall.end.x, wall.end.y])

                loss_val = wall.material.get_loss(router.frequency)

                # Vector Logic: Line Segment Intersection
                # Ray: Router + t * (Point - Router)
                # Wall: W_Start + u * (W_End - W_Start)

                v_ray = points - router_pos  # Vectors from Router to every Point
                v_wall = w_end - w_start  # Vector of the wall
                v_router_to_wstart = w_start - router_pos

                # Cross product in 2D is (a_x * b_y - a_y * b_x)
                # Denominator: v_ray x v_wall
                denom = v_ray[:, 0] * v_wall[1] - v_ray[:, 1] * v_wall[0]

                # Filter out parallel lines (denom ~ 0)
                # We use a mask to only compute valid intersections
                non_parallel = np.abs(denom) > 1e-9

                # Calculate t and u for intersection formulas
                # t = ((w_start - router) x v_wall) / denom
                # u = ((w_start - router) x v_ray) / denom

                # Numerator for t (Scalar, same for all rays relative to this wall)
                num_t = v_router_to_wstart[0] * v_wall[1] - v_router_to_wstart[1] * v_wall[0]

                # Numerator for u (Array, varies per ray)
                num_u = v_router_to_wstart[0] * v_ray[:, 1] - v_router_to_wstart[1] * v_ray[:, 0]

                t = np.zeros_like(denom)
                u = np.zeros_like(denom)

                t[non_parallel] = num_t / denom[non_parallel]
                u[non_parallel] = num_u[non_parallel] / denom[non_parallel]

                # Intersection Condition:
                # 0 <= u <= 1 (Intersection is within the wall segment)
                # 0 <= t <= 1 (Intersection is between Router and the Grid Point)
                intersects = (u >= 0) & (u <= 1) & (t >= 0) & (t <= 1)

                # Add loss to intersected points
                total_attenuation[intersects] += loss_val

            wall_loss_grid = total_attenuation.reshape(rows, cols)

        # 6. Final RSSI
        # RSSI = TxPower - FSPL - WallLoss
        rssi = router.tx_power - fspl - wall_loss_grid

        return rssi