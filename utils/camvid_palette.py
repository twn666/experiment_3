import numpy as np
from PIL import Image

CAMVID_COLORMAP = [
    (64, 128, 64),       # 0: Animal
    (192, 0, 128),       # 1: Archway
    (0, 128, 192),       # 2: Bicyclist
    (0, 128, 64),        # 3: Bridge
    (128, 0, 0),         # 4: Building
    (64, 0, 128),        # 5: Car
    (64, 0, 192),        # 6: CartLuggagePram
    (192, 128, 64),      # 7: Child
    (192, 192, 128),     # 8: Column_Pole
    (64, 64, 128),       # 9: Fence
    (128, 0, 192),       # 10: LaneMkgsDriv
    (192, 0, 64),        # 11: LaneMkgsNonDriv
    (128, 128, 64),      # 12: Misc_Text
    (192, 0, 192),       # 13: MotorcycleScooter
    (128, 64, 64),       # 14: OtherMoving
    (64, 192, 128),      # 15: ParkingBlock
    (64, 64, 0),         # 16: Pedestrian
    (128, 64, 128),      # 17: Road
    (128, 128, 192),     # 18: RoadShoulder
    (0, 0, 192),         # 19: Sidewalk
    (192, 128, 128),     # 20: SignSymbol
    (128, 128, 128),     # 21: Sky
    (64, 128, 192),      # 22: SUVPickupTruck
    (0, 0, 64),          # 23: TrafficCone
    (0, 64, 64),         # 24: TrafficLight
    (192, 64, 128),      # 25: Train
    (128, 128, 0),       # 26: Tree
    (192, 128, 192),     # 27: Truck_Bus
    (64, 0, 64),         # 28: Tunnel
    (192, 192, 0),       # 29: VegetationMisc
    (0, 0, 0),           # 30: Void
    (64, 192, 0)         # 31: Wall
]

def label_to_color(mask):
    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for i, c in enumerate(CAMVID_COLORMAP):
        color[mask == i] = c
    return Image.fromarray(color)
