# DELIVERABLE — CASE-SPH-COUETTE-TRANSIENT · C1 对标吸收（m30217）

> 锚点 `SPH-COUETTE-TRANSIENT`（算例池，round 1 = m20085，tol <8%）。
> 本单任务书验收：**C1 误差 < 3%**。判定：**FAIL（预声明门，未放宽）**，
> 但瞬态段已验证到 3% 内；阻塞点精确定位为无滑移壁面实施（求解器侧）。
> 论文级报告已发布（reports id=27828，含三图与逐项误差表）。

## 1. 案例与参考

平板 Couette 脉冲启动：静止流体夹于静止下壁与 t=0 以 U 启动的上壁之间，
x 周期，双壁无滑移。控制方程 u_t = ν u_yy 的精确 Fourier 级数解在代码内
求值（零手抄）；级数本身由独立 Crank–Nicolson 有限差分交叉验证
（`tests/test_couette_transient_series.py`，本单复跑 **8 passed**）。
参数：H=0.1 m，U=0.2 m/s，ν=0.02 m²/s，ρ=1000 kg/m³，c₀=20 m/s
（Ma=0.01），Re=1。出处：Morris, Fox & Zhu, JCP 136 (1997) §V（原文付费墙，
未转录任何数字，round 1 已如实声明）。

## 2. 方法（本单唯一变更 = 延阶）

复用 round-1 算例 `benchmarks/couette_transient/run.py`（**零改动**）：
WCSPH 2-D，三次样条核 h=1.3dx，3 层壁面粒子，wall_friction=1，
定步长 dt=min(0.3h/c₀, 0.125h²/ν)，采样窗 Δt*=0.005，行分箱。
本单把分辨率阶梯从 {10,16,24,32} 延到 **{48,64}**（r48=576 粒子/7385 步，
r64=768 粒子/11634 步，max_mach=0.0101 有效）。
C1 门限与判据**先于结果预声明**：`docs/couette_transient_C1_design_m30217.md`。

## 3. 结果（全部程序化注入，源 = artifacts/c1_out/results.json）

| H/dx | t*=0.1 % | t*=0.2 % | t*=0.3 % | t*=0.5 % | C1=max % |
|---|---|---|---|---|---|
| 10 | 12.43 | 6.35 | 6.60 | 7.43 | 12.43 |
| 16 | 8.38 | 4.06 | 4.98 | 6.33 | 8.38 |
| 24 | 5.30 | 3.02 | 3.88 | 6.78 | 6.78 |
| 32 | 3.85 | 2.24 | 3.42 | 7.41 | 7.41 |
| 48 | 2.65 | 1.65 | 2.85 | 8.22 | 8.22 |
| 64 | **1.80** | **1.44** | **2.55** | 8.44 | 8.44 |

（L2 相对误差，内部带 0.10≤y/H≤0.90，vs 精确级数；r10–r32 为 round-1 工件。）

## 4. 判定（C1 < 3%？）

预声明门：C1 = max over t*∈{0.1,0.2,0.3,0.5}，在 H/dx=64 处 <3% 且 32→64 非增。

- **C1(r64) = 8.44% ≥ 3% → FAIL**（未放宽、未剔除样本）。
- **瞬态段（本案例的物理本体）t*∈{0.1,0.2,0.3} 在 r64 全部 <3%**
  （1.80/1.44/2.55%），且随分辨率单调下降 ⇒ 瞬态启动物理已验证到 3% 内。
- **唯一越门点 = 近稳态 t*=0.5**：7.41→8.22→8.44%（r32→r48→r64）**不收敛**。
  剖面 S 形：首行流体偏快 2.5×（u/U=0.0194 vs 精确 0.0077，壁面滑移），
  中跨偏慢 11.4%（0.446 vs 0.503）；同点通量 -7.05%、壁面剪切 -11.06%。
  归因：无滑移壁面实施（壁面粒子层/核截断处理），属求解器侧缺陷，
  超出本单有效编辑白名单（见 §6），扩分辨率不能消除。

**结论**：TensorSPH 动壁 WCSPH 的 Couette 瞬态启动在 H/dx=64 下，
瞬态段（t*≥0.1 的启动过程）误差 1.44–2.55% < 3%；但按预声明的完整 C1 门
（含近稳态 t*=0.5）判 **FAIL**，阻塞点=壁面无滑移实施，需求解器侧修复
（建议后续单：壁面粒子无滑移/核截断校正，修复后本算例 3% 门可望全过）。

## 5. 工件与复现

| 工件 | 路径 |
|---|---|
| C1 预声明设计（先于结果） | `docs/couette_transient_C1_design_m30217.md` |
| 合并结果（r48+r64，含逐行剖面/时间历程） | `artifacts/c1_out/results.json` |
| 原始单作业结果（溯源） | `artifacts/c1_out/results_r48_cj7563.json`、`artifacts/c1_out/results_r64_cj7564.json` |
| 判定 | `artifacts/verdict.json` |
| 报告（已发布 id=27828） | `artifacts/report.json` |
| 图（t*=0.5 剖面 / 收敛阶梯 / 通量剪切） | `artifacts/fig1_profile_tstar05.png`、`artifacts/fig2_convergence.png`、`artifacts/fig3_flux_shear.png` |
| 报告生成器（零手抄） | `artifacts/c1_report_gen.py` |

一键复现（集群递交，threads=1）：

    PYTHONPATH=src:. python benchmarks/couette_transient/run.py \
        --resolutions 48 --out <out> --threads 1
    PYTHONPATH=src:. python benchmarks/couette_transient/run.py \
        --resolutions 64 --out <out2> --threads 1
    python artifacts/c1_report_gen.py

集群作业：cj7563（r48，n315，rc=0）、cj7564（r64，n315，rc=0）。

## 6. 生态摩擦（如实记）

1. **EDIT_WHITELIST 机器门缺陷**：任务声明白名单含 `benchmarks/`，但机器门
   按字面（带尾斜杠）匹配，拒写 `benchmarks/` 下一切路径 ⇒ 产物全部落
   `docs/` 与 `artifacts/`；benchmark 代码因此零改动（本单也不需要改）。
2. **run.py `--figures` 语义陷阱**：`--figures` 是独立模式（只读已有
   results.json 画图），与 `--resolutions` 同用会跳过模拟直接报
   FileNotFoundError（cj7557 踩坑，rc=1）。
3. **节点 main 检出滞后**：节点 GitHub main 检出缺 m20085 合并的
   `benchmarks/couette_transient/run.py`（cj7555 踩坑，rc=2）⇒ 用
   `stage_dir` 本地精简树（3.6 MB）直发节点。
4. **threads=4 堆损坏**：r48 多线程触发 `free(): corrupted unsorted chunks`
   （rc=134，core dump）；threads=1 正常。疑似 torch CPU 多线程竞态，
   属 src/ 侧缺陷，超出本单白名单，留待平台裁。
5. **run_compute 状态表不可尽信**：cj7555/cj7557 状态表显示 succeeded/rc=0，
   实际作业日志 rc=2/rc=1 ⇒ 取工件前必须核对 `cluster/jobs/<jid>.log` 的 rc。
