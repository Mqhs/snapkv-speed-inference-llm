# Efficient Inference for Large Language Models: SnapKV on Pythia-70M

本项目在 `EleutherAI/pythia-70m` 模型上实现了 **SnapKV** 无训练 KV 缓存压缩算法，并对比了 Baseline（无压缩）与 SnapKV 的性能差异。本作业为 **语言模型高效推理** 大作业的个人部分。

## 代码运行说明

1. 安装依赖：
   ```bash
   pip install torch transformers pandas psutil numpy
   ```

2. 运行实验：
   ```bash
   python main.py
   ```
    (或者运行实验记录.ipynb)
## 实验结果

**测试条件**  
- 模型：`EleutherAI/pythia-70m`
- 输入：PG‑19 第一本书的前 8192 个 token
- 生成：100 个新 token
- 设备：Kaggle GPU T4x2

| 方法      | PPL  | 内存增量 (MB)(cpu上测试) | TTFT (s) | TPOT (s) | 总时间 (s) |
|-----------|---------|---------------|----------|----------|------------|
| Baseline  | 32.8549   | 264.44        | 0.0163    | 0.0078   | 0.79      |
| SnapKV    | 32.8549   | -9.31         | 0.0100    | 0.0068   | 0.69      |
| **变化**  | 0   | -273.75       | -0.0063    | -0.0010  | -0.11      |

实验表明，snapkv方法有以下作用：
- **内存节省**：显著压缩内存占用（在cpu上测试时273.75 MB）（在gpu上可能由于开销较小，或kaggle环境影响内存监测，未发现明显内存节省）
- **质量损失**：PPL 几乎不变，几乎不影响模型输出
- **速度影响**：TTFT和TPOT均有降低，总时间降低约14%

SnapKV 在可接受的代价下，大幅降低了显存需求，并有一定加速效果。
```