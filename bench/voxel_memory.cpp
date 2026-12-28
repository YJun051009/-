// bench/voxel_memory.cpp
// 轻量级空间哈希地图 vs 稠密体素网格：内存占用与构建/查询耗时对比
// 对应申报书条目 3「轻量级空间哈希建模（内存占用降低 60% 以上）」
// 编译：clang++ -O2 -std=c++17 bench/voxel_memory.cpp -o bench/voxel_memory
// 运行：./bench/voxel_memory
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <unordered_map>
#include <vector>

struct Entry {
    uint64_t key;
    float value;
};

int main() {
    // 场景：100m x 100m x 30m 城市街区，体素 0.2m
    const double W = 100.0, H = 100.0, Z = 30.0, RES = 0.2;
    const int nx = int(W / RES), ny = int(H / RES), nz = int(Z / RES);
    const size_t n_voxels = size_t(nx) * ny * nz;
    std::printf("体素网格: %d x %d x %d = %.2f M voxels, 分辨率 %.2f m\n",
                nx, ny, nz, n_voxels / 1e6, RES);

    // 模拟激光雷达打到的表面点：地面 + 12 栋楼的立面，共 400,000 个点
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const int n_pts = 400000;
    std::vector<float> px(n_pts), py(n_pts), pz(n_pts);
    for (int i = 0; i < n_pts; ++i) {
        double r = u01(rng);
        if (r < 0.30) {  // 地面
            px[i] = float(u01(rng) * W);
            py[i] = float(u01(rng) * H);
            pz[i] = float(u01(rng) * 0.15);
        } else {         // 楼体立面
            int b = int(u01(rng) * 12);
            double bx = 4.0 + (b / 2) * 6.0, by = (b % 2 == 0 ? 3.5 : -3.5);
            double h = 6.0 + 2.0 * (b % 4);
            double face = u01(rng);
            double x, y, z = u01(rng) * h;
            if (face < 0.5) { x = bx + (u01(rng) - 0.5) * 4.0; y = by + (face < 0.25 ? 2.0 : -2.0); }
            else            { x = bx + (face < 0.75 ? 2.0 : -2.0); y = by + (u01(rng) - 0.5) * 4.0; }
            px[i] = float(x); py[i] = float(y); pz[i] = float(z + 0.03);
        }
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    // ---------- 1. 稠密体素网格：float 占据概率数组 ----------
    std::vector<float> dense(n_voxels, 0.0f);
    for (int i = 0; i < n_pts; ++i) {
        int ix = int(px[i] / RES), iy = int(py[i] / RES), iz = int(pz[i] / RES);
        if (ix >= 0 && ix < nx && iy >= 0 && iy < ny && iz >= 0 && iz < nz) {
            size_t idx = (size_t(iz) * ny + iy) * nx + ix;
            dense[idx] += 1.0f;
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    // ---------- 2. 空间哈希：仅存被占据体素 ----------
    std::unordered_map<uint64_t, float> hash;
    hash.reserve(size_t(n_pts) / 3);
    auto t2 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < n_pts; ++i) {
        int ix = int(px[i] / RES), iy = int(py[i] / RES), iz = int(pz[i] / RES);
        if (ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz) continue;
        uint64_t key = (uint64_t(iz) << 40) | (uint64_t(iy) << 20) | uint64_t(ix);
        hash[key] += 1.0f;
    }
    auto t3 = std::chrono::high_resolution_clock::now();

    double dense_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double hash_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    // 内存估算：稠密 = 全部体素 * 4B；空间哈希 = 桶数组 + 节点（key+value+指针/对齐 ≈ 32B）
    double dense_mb = double(n_voxels) * sizeof(float) / (1024.0 * 1024.0);
    size_t n_occ = hash.size();
    double hash_map_mb = (double(hash.bucket_count()) * sizeof(void*) +
                          double(n_occ) * 32.0) / (1024.0 * 1024.0);
    // 对照：EPIC 风格分块哈希（每块 16^3 体素，按需分配）——只分配含点的块
    const int BS = 16;
    std::unordered_map<uint64_t, int> blocks;
    for (const auto& kv : hash) {
        uint64_t k = kv.first;
        int ix = int(k & 0xFFFFF), iy = int((k >> 20) & 0xFFFFF), iz = int(k >> 40);
        uint64_t bk = (uint64_t(iz / BS) << 40) | (uint64_t(iy / BS) << 20) | uint64_t(ix / BS);
        blocks[bk] = 1;
    }
    double block_mb = double(blocks.size()) * (BS * BS * BS * sizeof(float)) / (1024.0 * 1024.0) +
                      double(blocks.bucket_count()) * sizeof(void*) / (1024.0 * 1024.0) +
                      double(blocks.size()) * 32.0 / (1024.0 * 1024.0);

    // ---------- 查询耗时：10 万次体素查询 ----------
    const int n_q = 100000;
    std::vector<int> qx(n_q), qy(n_q), qz(n_q);
    for (int i = 0; i < n_q; ++i) {
        qx[i] = int(u01(rng) * nx); qy[i] = int(u01(rng) * ny); qz[i] = int(u01(rng) * nz);
    }
    volatile float sink = 0.f;
    auto q0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < n_q; ++i) {
        sink += dense[(size_t(qz[i]) * ny + qy[i]) * nx + qx[i]];
    }
    auto q1 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < n_q; ++i) {
        uint64_t key = (uint64_t(qz[i]) << 40) | (uint64_t(qy[i]) << 20) | uint64_t(qx[i]);
        auto it = hash.find(key);
        if (it != hash.end()) sink += it->second;
    }
    auto q2 = std::chrono::high_resolution_clock::now();
    double qd = std::chrono::duration<double, std::milli>(q1 - q0).count();
    double qh = std::chrono::duration<double, std::milli>(q2 - q1).count();

    std::printf("\n点数=%d  被占据体素=%zu (稀疏率 %.2f%%)\n", n_pts, n_occ,
                100.0 * (1.0 - double(n_occ) / double(n_voxels)));
    std::printf("方法\t\t内存(MiB)\t构建耗时(ms)\t10万次查询(ms)\n");
    std::printf("稠密体素网格\t%.2f\t\t%.2f\t\t%.2f\n", dense_mb, dense_ms, qd);
    std::printf("空间哈希(逐体素)\t%.2f\t\t%.2f\t\t%.2f\n", hash_map_mb, hash_ms, qh);
    std::printf("分块空间哈希(16^3)\t%.2f\t\t-\t\t-\n", block_mb);
    std::printf("\n内存降幅(哈希 vs 稠密): %.1f%%\n", (1.0 - hash_map_mb / dense_mb) * 100.0);
    std::printf("内存降幅(分块哈希 vs 稠密): %.1f%%\n", (1.0 - block_mb / dense_mb) * 100.0);
    return 0;
}
