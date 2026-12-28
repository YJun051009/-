#!/usr/bin/env bash
# 一键复现全部实验与图表（需 numpy / matplotlib，可用 pip 安装）
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/sim_src:${PYTHONPATH:-}"

echo "== 实验一：退化场景多模态融合定位 =="
python3 experiments/exp1_fusion_degraded.py

echo "== 实验二：IMM 多模型运动预测 =="
python3 experiments/exp2_imm_prediction.py

echo "== 实验三：体素地图内存占用（C++，需要 clang++/g++） =="
# 逐个探测可用的 macOS SDK（个别新 SDK 链接会报 tapi error: malformed file）
pick_sdk() {
  [ "$(uname)" = "Darwin" ] || return 0
  for cand in $(ls -d /Library/Developer/CommandLineTools/SDKs/MacOSX*.sdk 2>/dev/null | sort -V); do
    if echo 'int main(){return 0;}' | clang++ -isysroot "$cand" -x c++ - -o bench/.sdk_probe 2>/dev/null; then
      rm -f bench/.sdk_probe
      echo "$cand"
      return 0
    fi
  done
  return 0
}
SDK_PATH="$(pick_sdk)"
SDK_FLAG=""
if [ -n "$SDK_PATH" ]; then SDK_FLAG="-isysroot $SDK_PATH"; fi
clang++ -O2 -std=c++17 $SDK_FLAG bench/voxel_memory.cpp -o bench/voxel_memory
./bench/voxel_memory | tee experiments/results/exp3_voxel_memory.txt

echo "== 实验四：闭环避障仿真（固定阈值 vs 动态阈值） =="
python3 experiments/exp4_closed_loop.py 30

echo "== 实验五：端到端闭环——机载融合定位退化 =="
python3 experiments/exp5_end_to_end.py 20

echo "== 实验六：闭环预测消融（IMM vs CV） =="
python3 experiments/exp6_pred_closed_loop.py 30

echo "== 实验七：多目标全局任务规划（TSP + 多机分配） =="
python3 experiments/exp7_mission_tsp.py

echo "== 实验八：多目标跟踪关联（贪婪 vs ByteTrack 两阶段） =="
python3 experiments/exp8_mot_tracking.py 10

echo "== 实验九：轻量体素地图（空间哈希 vs 稠密栅格，Python 侧） =="
python3 experiments/exp9_hash_map.py

echo "== 单元测试 =="
python3 -m unittest discover -s tests

echo "== 绘图与演示动画 =="
python3 experiments/make_figures.py
python3 experiments/make_animation.py
echo "完成：结果在 experiments/results/，图表与动画在 docs/figures/"
