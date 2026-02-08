from enum import Enum

# Physics Constants
SPEED_OF_LIGHT = 299792458  # m/s

# Frequencies
FREQ_2_4_GHZ = 2.4e9
FREQ_5_GHZ = 5.0e9

# Simulation Settings
GRID_RESOLUTION = 0.2  # Meters per grid cell (Lower = Higher Res)
TX_POWER_DBM = 20.0    # Default Router Power

# Heatmap Limits (dBm)
RSSI_MAX = -30.0  # Excellent signal
RSSI_MIN = -90.0  # Dead zone

class WallMaterial(Enum):
    """
    Attenuation values (dB loss) for (2.4GHz, 5GHz).
    """
    CONCRETE = (12.0, 15.0)
    BRICK = (6.0, 10.0)
    DRYWALL = (3.0, 4.0)
    GLASS = (2.0, 3.0)
    WOOD = (4.0, 6.0)

    def get_loss(self, freq: float) -> float:
        """Return loss based on frequency."""
        idx = 1 if freq > 4.0e9 else 0
        return self.value[idx]