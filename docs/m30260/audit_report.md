# 独立复核 R3 · BENCH-SPH-LAMB-OSEEN-VORTEX（TensorSPH）

**headline: PASS** — 上轮（m30244）PASS 结论经独立复核成立：重跑逐位复现、参考值独立四路核验、测量管线独立复算、篡改检查干净。

- 任务：m30260（独立复核官，不信任上轮报告）
- 被复核对象：分支 agent/m30244（5 个提交，cherry-pick 至本分支，基线 = GitHub main 1017ebdc）
- 复核重跑：集群作业 cj7661（节点 n315，rc=0，wall 569.2 s，配置零改动）
- 日期：2026-12-05

## ① 问题与参考值出处

2D Lamb-Oseen 涡（Gaussian 涡）在 1.0×1.0 m 双周期方箱中粘性衰减，精确解

    u_theta(r,t) = Gamma/(2 pi r) [1 - exp(-r^2/(4 nu (t+t0)))],  t0 = r0^2/(4 nu)

参数：Gamma=1.0 m2/s，nu=0.01 m2/s，r0=0.1 m，t0=0.25 s，采样 t=0.5/1.0 s，
容差 rel_tol=0.1（10 % 相对），门控量=最细档 dx=0.025 m 主臂 A（ISPH+投影）全部 6 项检查。

参考值出处（规格书）：Oseen (1912)；Lamb, *Hydrodynamics* 6th ed. (1932) art. 334；
峰值系数 0.6382 与核半径系数 2.2418 为闭式解的标准常数。

**独立核验（本单 audit_verify_refs.py，方法与上轮不同：稠密对数网格+抛物峰值、
直接 r 最大化、梯形+辛普森双积分、n_images=6 周期镜像和）**：

| 参考量 | 规格书 | 本单独立复算 | 相对差 |
|---|---|---|---|
| u_max(t=0.5) | 0.586405 | 0.5864050696 | +1.2e-5 % |
| u_max(t=1.0) | 0.454227 | 0.4542274138 | +9.1e-5 % |
| r_c(t=0.5) | 0.194147 | 0.1941547980 | +4.0e-3 % |
| r_c(t=1.0) | 0.250642 | 0.2506527664 | +4.3e-3 % |
| Gamma_total | 1.0 | 0.9999998875 | -1.1e-5 % |

峰值系数独立复算 0.6381727（规格 0.6382）、核半径系数 2.2419065（规格 2.2418）；
衰减比 u_max(1.0)/u_max(0.5)=0.774597（规格引 0.7745）、增长比 r_c 1.290994（规格引 1.291）。
周期镜像和（n_images=6）u_max(t=0.5)=0.582803，与上轮 n_images=4 的 0.582799 四位一致。
**结论：参考值出处对得上，来源可信。**

## ② 方法与实现

- 接力：`git merge agent/m30244` 因 unrelated histories 被拒（本地 api-sync 基线
  ce51dcef 与 GitHub main 1017ebdc 树相同但历史不同源），按任务预案
  `git cherry-pick ce51dcef..agent/m30244` 干净落地 5 个提交。
- 重跑：`python benchmarks/SPH-LAMB-OSEEN-VORTEX/run_full_r3.py`（= verdict.json
  的 repro_cmd，双臂 A/B × 双档 dx=0.05/0.025，shifting=1.0，t_end=1.0），
  经 run_compute 递交集群（预计 >10 min，禁指定节点），cj7661 在 n315 跑完。
- 独立复算：audit_recompute.py 从 results.json 保存的原始方位角剖面
  （profile_grid/profile_values）用不同方法重测——±3 点窗最小二乘二次拟合峰值
  （harness 用 3 点公式）、Catmull-Rom 插值取 R 处环量（harness 用最近网格点）、
  核方差 sigma_W^2 独立重算。

## ③ 参数表

| 参数 | 值 |
|---|---|
| Gamma | 1.0 m2/s |
| nu | 0.01 m2/s |
| r0 / t0 | 0.1 m / 0.25 s |
| box | 1.0 x 1.0 m（双周期） |
| rho0 | 1000 kg/m3 |
| kernel | cubic spline, h = 1.3 dx |
| dx（门控档） | 0.025 m（1600 粒子，312 步，dt=0.00321 s） |
| 采样时刻 | 0.5 s, 1.0 s（步索引精确命中） |
| 环量门控半径 | R = 0.2 m = 2 r0（运行前预声明） |
| 容差 | 10 % 相对（rel_tol=0.1，未改动） |

## ④ 对照表（ref vs got，独立复算 rel_error）

主臂 A（ISPH+投影），dx=0.025 m，cj7661 重跑：

| 检查量 | ref | got | rel_error | 10% 门 | 判定 |
|---|---|---|---|---|---|
| u_max(t=0.5) | 0.586405 | 0.570135 | -2.775 % | 内 | PASS |
| r_c(t=0.5) | 0.194147 | 0.195229 | +0.557 % | 内 | PASS |
| Gamma(R=0.2, t=0.5) | 0.736403 | 0.713593 | -3.097 % | 内 | PASS |
| u_max(t=1.0) | 0.454227 | 0.427293 | -5.930 % | 内 | PASS |
| r_c(t=1.0) | 0.250642 | 0.234508 | -6.437 % | 内 | PASS |
| Gamma(R=0.2, t=1.0) | 0.550671 | 0.523995 | -4.844 % | 内 | PASS |

**6/6 通过 → 主臂 PASS。** 次臂 B（WCSPH，同检查同容差）：u_max(t=1.0) -16.57 %、
r_c(t=0.5) +19.97 %、Gamma(0.2,t=1.0) -17.06 % → FAIL（预声明只报告不门控）。

独立复算 vs harness 测量值（同一份保存剖面）：u_max 最大差 0.29 %、
Gamma(R=0.2) 逐位一致（R 恰在网格上）、r_c 最大差 2.55 %（拟合方法差，
±3 点窗 LSQ vs 3 点公式，剖面峰值宽平所致）——测量管线无系统性偏差，
报告误差为求解器误差而非诊断误差。

## ⑤ 收敛性/敏感性（至少两点）

1. **分辨率敏感性（arm A 两档）**：u_max 误差 dx=0.05 → +7.53 %（t=1.0 档
   最大绝对误差），dx=0.025 → 5.93 %；观察阶 0.34，远低于 1——误差
   分辨率不敏感，是算子截断残差（1/r 尾部）+ 平流耦合的模型性缺陷，
   不是可收敛掉的截断误差。上轮已定位：粘性对算子在核内 r<1.5h 的相对误差
   dx=0.05 为 17.2 %、dx=0.025 为 6.0 %，有效粘度 1.06-1.13×nu（arm A）。
2. **周期镜像敏感性**：精确周期解（镜像和）与无界闭式差 -0.62 %（u_max, t=0.5）
   与 -1.67 %（u_max, t=1.0）——远小于 10 % 容差，设计书峰值参考对周期问题有效；
   但最大内切圆（R=0.5）总环量即使精确解也只有 0.7857（-21.4 %，周期回流），
   故环量门控必须用设计书自己的离散检查 Gamma(R,t) 于预声明 R=0.2 m
   （该半径处周期修正 <1 %）。此解释在 case.json 中运行前已声明，非事后放宽。
3. **确定性**：cj7661 重跑与上轮 cj7402 全部物理量逐位一致（仅 wall 时间不同），
   晶格初值+单线程 torch，无随机源。

## ⑥ 失败模式、工件路径与摩擦

- 失败模式（若 FAIL 时）：粘性对算子（Morris/Monaghan 图 Laplacian，双臂共用）
  在核内对精确 nu*lap(u) 的相对误差 + 拉格朗日平流耦合使有效粘度膨胀
  1.06-1.59×nu；冻结晶格纯扩散对照（无平流无投影）复现闭式到 2.0 %（u_max），
  把缺陷隔离到平流/投影耦合而非扩散算子本身。本单 PASS，此段仅作记录。
- 篡改检查（git diff 1017ebdc..HEAD）：仅新增案例目录、旧入口改文档化转发器
  （规格 suggested_command 保持可用）、测试**加严**（估计器偏差/判决一致性/
  双臂报告/shifting 回归，无放宽容差、无改参考、无硬编码 got）、删除 m30055
  草稿 _proto_metrics.py。case.json/verdict.json 参考值与规格逐字节一致，
  rel_tol=0.1 未动。**干净。**
- 工件：
  - benchmarks/SPH-LAMB-OSEEN-VORTEX/audit.json（本单判决）
  - benchmarks/SPH-LAMB-OSEEN-VORTEX/audit_verify_refs.py + audit_ref_check.json
  - benchmarks/SPH-LAMB-OSEEN-VORTEX/audit_recompute.py + audit_recompute.json
  - benchmarks/SPH-LAMB-OSEEN-VORTEX/audit_compute.py（got/rel_error 独立复算）
  - benchmarks/SPH-LAMB-OSEEN-VORTEX/audit_make_figures.py + figures/audit_fig*.png
  - benchmarks/SPH-LAMB-OSEEN-VORTEX/results.json + verdict.json（cj7661 重跑刷新）
  - 集群作业 cj7661（n315，rc=0）
- 生态摩擦（如实记）：
  1. 本地 main 分支落后 GitHub main（dc34ad52 vs 1017ebdc），`git diff main...HEAD`
     会混入他单提交，篡改检查必须对 1017ebdc 做；
  2. 开工三查中 oss_solutions 无 API 端点且 psql 无 SELECT 权限（root 用户），
     本席无法查询，knowledge_base 与 negative_knowledge_ledger 经 API 查询
     （TensorSPH/SPH/vortex 关键词均 0 命中）；
  3. 集群多节点 torch 多线程 glibc 堆损坏（上轮 cj7575/cj7640 签名），
     本单沿用单线程 pin 方案，未再触发。

## 误差判定（显式回答）

关键量 vs 基准误差逐项：-2.775 % / +0.557 % / -3.097 % / -5.930 % / -6.437 % /
-4.844 %（主臂 A dx=0.025，6 项）。**是否 <3 %：否**——6 项中 4 项在 3 %-6.4 %
之间，但全部在规格声明的 10 % 容差内；本案例规格容差即 10 %（rel_tol=0.1，
门控量 peak_velocity_decay_law），按规格判 PASS。次臂 B 有 3 项超 10 %（FAIL，
不门控）。参考值侧误差 <5e-3 %（独立复算 vs 规格书）。
