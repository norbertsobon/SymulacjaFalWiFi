from dataclasses import dataclass
from src.constants import WallMaterial

@dataclass
class Point:
    x: float
    y: float

@dataclass
class Wall:
    start: Point
    end: Point
    material: WallMaterial

    @property
    def thickness(self) -> int:
        return 4  # Visual thickness in pixels

@dataclass
class Router:
    location: Point
    frequency: float = 2.4e9
    tx_power: float = 20.0