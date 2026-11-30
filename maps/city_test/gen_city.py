#!/usr/bin/env python3
# 用法: python3 gen_city.py [楼栋数N=5] [街道净宽m=5] [--keep-pillars]
# 默认生成纯楼宇场景（剔除 ego_test 的四根柱子）；同时导出 city_map.txt（M2.3）
import os, sys, re, random

args = [a for a in sys.argv[1:] if not a.startswith('--')]
KEEP = '--keep-pillars' in sys.argv
N   = int(args[0])   if len(args) > 0 else 5
GAP = float(args[1]) if len(args) > 1 else 5.0
WORLDS = os.path.expanduser('~/PX4-Autopilot/Tools/simulation/gazebo-classic/sitl_gazebo-classic/worlds')
src, dst = os.path.join(WORLDS,'ego_test.world'), os.path.join(WORLDS,'ego_city.world')

random.seed(42)
BX = BY = 4.0
x0, dx = 4.0, 6.0
row_y = GAP/2 + BY/2

TPL = """  <model name='bld_{i}'>
    <static>true</static>
    <pose>{x:.2f} {y:.2f} {hz:.2f} 0 0 0</pose>
    <link name='link'>
      <collision name='c'><geometry><box><size>{bx} {by} {h:.2f}</size></box></geometry></collision>
      <visual name='v'><geometry><box><size>{bx} {by} {h:.2f}</size></box></geometry>
        <material><ambient>0.55 0.55 0.6 1</ambient><diffuse>0.55 0.55 0.6 1</diffuse></material>
      </visual>
    </link>
  </model>
"""

blocks, rows = [], []
for i in range(N):
    x = x0 + (i//2)*dx
    y = row_y if i % 2 == 0 else -row_y
    h = random.choice([6.0, 8.0, 10.0, 12.0])
    blocks.append(TPL.format(i=i, x=x, y=y, hz=h/2, bx=BX, by=BY, h=h))
    rows.append(f'bld_{i}  x={x:.2f}  y={y:.2f}  size={BX:.0f}x{BY:.0f}x{h:.1f}m')

with open(src) as f: world = f.read()
if not KEEP:
    world, n = re.subn(r"\s*<model name='pillar\d'>.*?</model>", "", world, flags=re.S)
    print(f'剔除柱子 {n} 根')
assert '</world>' in world, 'ego_test.world 结构异常'
world = world.replace('</world>', '\n'.join(blocks) + '\n</world>')
with open(dst,'w') as f: f.write(world)
with open(os.path.expanduser('~/city_test/city_map.txt'),'w') as f:
    f.write(f'# N={N} 街宽={GAP}m 柱子={"保留" if KEEP else "已剔除"}\n' + '\n'.join(rows) + '\n')
print(f'OK: {N}栋楼 -> ego_city.world + city_map.txt')
