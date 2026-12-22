"""Optional mesh preparation only. Clipped assets are already supplied."""
from pathlib import Path
import trimesh

folder=Path(__file__).resolve().parent/'sim'/'assets'
for side in 'LR':
    mesh=trimesh.load(folder/f'Trial_{side}.stl')
    mount=mesh.slice_plane([0,125.5,0],[0,-1,0],cap=True)
    assert mount.is_watertight
    mount.export(folder/f'Mount_{side}.stl')
