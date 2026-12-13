"""Subaru Impreza WRX Type R STi (GC8 coupé), 1997-2000 : mêmes faces que la berline, deux portes."""
from car_specs import GC8

CAR = dict(
    GC8,
    windows=[[(.66, .965), (.10, 1.305), (-.30, 1.335), (-.46, 1.33), (-.46, .965)],
             [(-.53, .965), (-.53, 1.327), (-.72, 1.295), (-1.04, 1.085), (-1.04, .975)]],
    doors=[[(.63, .24), (.66, .93), (.05, 1.345), (-.30, 1.362), (-.495, 1.36), (-.50, .24)]],
    handles=[(-.38, .81)], names=("IMPREZA", "STi TYPE R"))
