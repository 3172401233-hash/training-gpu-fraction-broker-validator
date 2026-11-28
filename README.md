# training-gpu-fraction-broker-validator

验证 GPU 分数（fraction）、MPS 配额和抢占状态的纯记账型 broker。

## 重要说明：不连接真实 GPU

本项目**不连接、不探测、不操作任何真实 GPU**。它不依赖 CUDA、
`nvidia-smi`、MPS 控制守护进程或任何驱动接口，可以在没有 GPU 的
机器上运行。broker 只维护 GPU 卡、fraction 配额与任务分配的账本
（bookkeeping），用于验证调度逻辑：分配是否超卖、取消后 fraction
是否归还、节点故障后任务是否被迁移或重新排队。

## 环境

- Python 3.8.2+（仅标准库，无第三方依赖）

## 功能

- **fraction 申请**：任务申请 `(0, 1]` 的 GPU 份额，broker 按
  best-fit 打包到物理卡，避免按整数卡分配造成的高估/低估。
- **小任务合并**：份额小于 `0.25` 的任务优先合并到已有任务的卡上，
  保留整卡给大任务；`defragment()` 可把散落的小任务进一步聚拢。
- **不可分割内核**：`indivisible=True` 的任务必须落在单张卡上。
- **张量切分**：`tensor_shards=N` 的任务把份额均分到同一节点的
  N 张卡上（张量并行共置约束）。
- **MPS 配额与超卖**：每卡有硬配额 `mps_quota`，可配置 `oversell`
  倍率超卖；`strict_mps=True` 的任务只占用硬配额槽位。
- **取消归还**：`cancel()` 归还 fraction 并唤醒排队任务。
- **迁移与节点故障**：`migrate()` 迁移任务（目标节点满时回退原卡），
  `fail_node()` 将节点下线并把受害任务迁移或重新排队。
- **回收动作**：所有释放、迁移、重排队、碎片整理都记录为
  `RecoveryAction`，通过 `report()` 输出分配、未用 fraction 和回收动作。

## 快速示例

```python
from fraction_broker import FractionBroker, GPU, Task

broker = FractionBroker()
broker.add_gpu(GPU(gpu_id="n0-g0", node="n0", mps_quota=8, oversell=1.5))
broker.add_gpu(GPU(gpu_id="n0-g1", node="n0"))

broker.submit(Task("train-a", fraction=0.4))
broker.submit(Task("train-b", fraction=0.8, tensor_shards=2))
broker.cancel("train-a")            # fraction 归还，排队任务被唤醒

report = broker.report()
print(report["allocations"])        # 每个任务的卡级分配
print(report["unused_fraction"])    # 每张卡的未用 fraction
print(report["recovery_actions"])   # 回收/迁移动作
```

## 运行测试

```bash
python -m unittest
```

测试覆盖：并发申请（多线程不超卖）、取消归还与唤醒、MPS 配额与
超卖、严格配额任务、小任务合并与碎片整理、不可分割内核、张量切分
共置、节点故障迁移/重排队、手动迁移回退。

## 文件

- `fraction_broker.py` — broker 实现（`Task` / `GPU` / `FractionBroker`）
- `test_fraction_broker.py` — unittest 测试套件
