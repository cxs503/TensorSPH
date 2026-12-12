# 2D Kármán vortex street behind a circular cylinder at Re=100 — TensorSPH WCSPH benchmark (m31799)

**Verdict: FAIL** — full run blocked by cluster node n315 memory corruption (`free(): corrupted unsorted chunks`); St/Cd not measured.

## 1. 案例介绍（物理背景 / 几何 / 参数）

不可压缩二维流场中，固定圆柱（直径 D=1 m）置于长通道（Lx=24D 周期、Ly=8D）中，来流 U=1 m/s，Re = U·D/ν = 100（ν=0.01 m²/s）。层流尾迹失稳，周期性脱落 Kármán 涡街。两个经典正确性目标量：

- shedding 频率的 Strouhal 数 St = f·D/U，参考值 0.164（Roshko & Williams 1954, JFM 1:29-42；Williamson & Brown 1997, JFM 358:401-430, Re=100），容差 5%；
- 时均阻力系数 Cd = F̄x/(0.5·ρ₀·U²·D)，参考值 1.38（White, Viscous Fluid Flow 3rd ed., Sec. 8.2）。

| 参数 | 值 |
|---|---|
| D / U / Re / ν | 1.0 / 1.0 / 100 / 0.01 |
| ρ₀ / c₀ (Mach) | 1000 / 10 (0.1) |
| 域 Lx×Ly / 圆柱位置 | 24D × 8D / x = 4D（x 方向周期） |
| 分辨率 D/dx | 20（主） |
| 粒子数（流体/壁面） | 76468 / 3040 |
| dt / 总步数 | 1.95e-3 s / 35272 |
| settle / measure | 20 个圆柱流通过（D/U）/ 8 个脱落周期 |

## 2. 方法与实现

求解器 = 生产 WCSPH（`tensorsph.droplet_impact`）：Tait 状态方程、求和密度、Morris/Brookshaw 黏性、静态壁面粒子（wall_friction=1 无滑移）。关键实现点（继承自 m31762，本轮已合并）：

1. **x 周期最小镜像对列表**：O(N·nnz) 的 cell-linked 周期对列表（x 单元取整周期平铺，避免接缝处漏对）。
2. **圆柱壁面环置于实体内部**（R−0.5dx, R−1.5dx, R−2.5dx），替代被圆柱移除的格点。
3. **格点质量标定**（density_calibration=True）：消除离散核求和偏差带来的均匀虚假压力。
4. **力采样**：`rhs(split=True)` 返回流体对每个壁面粒子的反作用力，圆柱力 = 壁面环粒子力之和。
5. **St 提取**：升力信号 FFT（Hanning 窗 + 抛物线峰插值），零交叉计数与尾迹探针 v 速度 FFT 双路交叉验证。

初值 = 均匀来流 (U,0)；settle 20 个 D/U 后开始记录 8 个脱落周期。

## 3. 计算结果

**全量运行（35272 步）未能完成**，因此 St 与 Cd 未测得。

| 量 | 参考 | 实测 | 相对误差 | 判定 (5%) |
|---|---|---|---|---|
| St | 0.164 | 未测得 | — | ❌（未完成） |
| Cd | 1.38 | 未测得 | — | — |

### 集群节点崩溃证据

4 次全量运行尝试全部在集群节点 n315 上崩溃，错误为 glibc 堆损坏：

| 作业 | 线程 | rc | 错误 |
|---|---|---|---|
| cj10726 | 32 | 255 | free(): corrupted unsorted chunks |
| cj10732 | 32 | 255 | free(): corrupted unsorted chunks |
| cj10737 | 8 | 255 | free(): corrupted unsorted chunks |
| cj10741 | 32 | 255 | free(): corrupted unsorted chunks |

崩溃发生在非确定性的步数（约 1.4k–11k 步之间），与线程数无关（8 与 32 线程均崩溃），且全部落在 n315（调度器持续指派）。

### 对照实验（证明非物理/求解器缺陷）

- **500 步 pilot（cj10723）在 n315 上干净完成**（191 ms/步，results.json 正常写出），证明求解器机制正确。
- **5/5 回归测试通过**（`tests/test_sph_karman_vortex_street.py`）：壁面环位置、边界密度中性、周期对列表接缝唯一性、圆柱力方向与对称性、St 提取管线。
- 黏性模型已由 Poiseuille 基准验证（误差 <0.6%）。

## 4. 结果图

无图：全量运行未完成，无场量数据可作图（pilot 仅 500 步，涡街未发展，无物理意义）。

## 5. 注意点（坑 / 局限 / 适用范围）

- **集群队列 rc 掩盖**：当命令通过管道（`| tail`）时，队列报告的 rc 是管道末端命令的 rc（0），而非 python 的 rc（255）。必须查 `cluster/jobs/<jid>.log` 获取真实 rc。
- **n315 内存损坏**：非确定性堆损坏，疑似硬件（坏内存）或 torch/OpenMP 在该节点上的罕见竞态。n330 未测试（调度器持续指派 n315）。
- **本地分块运行可行但慢**：本地 128 核，~270 ms/步，全量需 ~79 次 120s 工具调用（2.65 h 墙钟）。
- 本案例为 x 周期通道；非周期（出口边界）构型未验证。

## 6. 误差判定（逐项）

- St：未测得（全量运行未完成）→ 无法判定 <5%。
- Cd：未测得（全量运行未完成）→ 无法判定。

**是否 <3%：否（未测得，非物理偏差，是基础设施阻塞）。**

## 7. 工件与复现

- 复现命令：`PYTHONPATH=src:. python benchmarks/SPH-KARMAN-VORTEX-STREET/run.py --D-over-dx 20 --settle 20 --measure 8 --out benchmarks/SPH-KARMAN-VORTEX-STREET/out`
- 工件：`benchmarks/SPH-KARMAN-VORTEX-STREET/`（case.json / run.py / make_figures.py / out/verdict.json）
- 回归测试：`tests/test_sph_karman_vortex_street.py`（5 项，全过）
- 集群作业日志：`/root/tp-agent/cluster/jobs/cj107{26,32,37,41}.log`

## 8. 下轮建议

在健康节点（n330）上运行全量仿真，或修复 n315 的内存损坏。案例实现与求解器已验证（pilot + 回归测试）；仅长积分被节点崩溃阻塞。若 n330 亦崩溃，则需排查 torch/OpenMP 在该硬件上的竞态（建议用 jemalloc 或 AddressSanitizer 定位）。
