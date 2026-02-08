import numpy as np
from typing import List, Tuple
from src.models import Wall, Router, Point
from src.physics import SignalEngine
from src.constants import FREQ_2_4_GHZ, FREQ_5_GHZ, GRID_RESOLUTION


class Optimizer:
    @staticmethod
    def find_optimal_location(
            width: float,
            height: float,
            walls: List[Wall],
            frequency: float = FREQ_5_GHZ
    ) -> Tuple[Point, float]:
        """
        Scans the floor plan to find the router position that maximizes signal coverage.

        Returns:
            (Best Point, Max Coverage Percentage)
        """
        # 1. Define Search Grid (Coarser than simulation grid for performance)
        step_size = 1.0  # Check every 1 meter
        search_x = np.arange(step_size, width, step_size)
        search_y = np.arange(step_size, height, step_size)

        best_score = -1.0
        best_location = Point(width / 2, height / 2)

        # 2. Iterate through candidate positions
        # Note: In a real production app, this would be parallelized.
        for x in search_x:
            for y in search_y:
                # Create a temporary router at candidate location
                candidate_router = Router(
                    location=Point(x, y),
                    frequency=frequency,
                    tx_power=20.0
                )

                # Run Physics Engine
                rssi_map = SignalEngine.compute_heatmap(
                    width, height, GRID_RESOLUTION, candidate_router, walls
                )

                # 3. Calculate Score (Coverage Metric)
                # We define "Good Signal" as > -75 dBm
                good_signal_mask = rssi_map > -75.0
                score = np.mean(good_signal_mask)  # Percentage of area covered

                if score > best_score:
                    best_score = score
                    best_location = Point(x, y)

        return best_location, best_score * 100.0