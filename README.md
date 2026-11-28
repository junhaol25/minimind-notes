# minimind-notes

> 我的 MiniMind 学习笔记与实践记录。
>
> 本仓库是**个人学习记录**，核心代码与设计来自 [jingyaogong/minimind](https://github.com/jingyaogong/minimind)。
> 原始 README 已保留为 [README_upstream.md](./README_upstream.md)（英文版：[README_en.md](./README_en.md)）。
> 项目基于 **Apache-2.0** 协议，版权归原作者所有，详见 [LICENSE](./LICENSE)。
>
> 如果你是来找官方项目的，请直接访问上游仓库；本仓库主要用于记录我个人阅读、运行和修改的过程。

---

## 目录

- [这个仓库是什么](#这个仓库是什么)
- [上游项目与引用](#上游项目与引用)
- [我的环境](#我的环境)
- [代码结构速览](#代码结构速览)
- [学习路线与笔记框架](#学习路线与笔记框架)
- [实验记录](#实验记录)
- [学习日志](#学习日志)
- [TODO](#todo)
- [许可与致谢](#许可与致谢)

---

## 这个仓库是什么

- 记录我阅读、运行、修改 MiniMind 的全过程；
- 保存可复现的环境配置、运行命令、实验现象与踩坑记录；
- 代码主线跟随上游，**我的改动会在笔记中明确标注**，避免和原项目混淆；
- 目标是把「能跑」推进到「能讲清楚每一步为什么这样做」。

## 上游项目与引用

MiniMind 是一个「从 0 手写大模型全流程」的开源教程项目：仅用约 3 块钱成本、2 小时训练，就能训练出约 64M 参数的小语言模型，覆盖 MoE、Pretrain、SFT、LoRA、DPO、PPO/GRPO、Agentic RL、蒸馏等完整链路，核心算法均为 PyTorch 原生实现。

| 资源 | 链接 |
|---|---|
| 官方仓库 | https://github.com/jingyaogong/minimind |
| 原始 README（本仓库备份） | [README_upstream.md](./README_upstream.md) |
| 模型权重（ModelScope） | https://www.modelscope.cn/models/gongjy/minimind-3-pytorch |
| 模型权重（HuggingFace） | https://huggingface.co/jingyaogong/minimind-3-pytorch |
| 在线体验 | https://www.modelscope.cn/studios/gongjy/MiniMind |
| 数据集 | https://www.modelscope.cn/datasets/gongjy/minimind_dataset |

## 我的环境

| 项 | 值 |
|---|---|
| 服务器 | 4 × NVIDIA L40（46GB），驱动 570.124.06，CUDA 12.8 |
| Python | 3.10.20（`uv venv`） |
| torch | 2.6.0+cu124（`torch.cuda.is_available() == True`） |
| transformers | 4.57.6 |
| numpy | 1.26.4 |
| 包管理 | uv（缓存目录 `~/.cache/uv`，venv 通过硬链接复用缓存） |

环境复现：

```bash
# 创建环境
uv venv --python 3.10 .venv

# 安装依赖（国内可用阿里云镜像）
uv pip install --index-url https://mirrors.aliyun.com/pypi/simple \
  --python .venv/bin/python -r requirements.txt "torch==2.6.0"

# 激活
source .venv/bin/activate
```

> 说明：`requirements.txt` 中 torch 是注释状态，需要按自己的 CUDA 版本单独安装；
> `.venv/`、模型权重、`out/` 等大文件已通过 `.gitignore` 排除，不入库。

## 代码结构速览

| 路径 | 作用 | 笔记 |
|---|---|---|
| `model/model_minimind.py` | 模型主体：Attention、RoPE、MoE、Transformer Block | 待补充 |
| `model/model_lora.py` | LoRA 实现 | 待补充 |
| `model/tokenizer.json` | 分词器配置 | 待补充 |
| `dataset/lm_dataset.py` | 数据集加载与预处理 | 待补充 |
| `trainer/train_pretrain.py` | 预训练 | 待补充 |
| `trainer/train_full_sft.py` | 全参 SFT | 待补充 |
| `trainer/train_lora.py` | LoRA 微调 | 待补充 |
| `trainer/train_dpo.py` | DPO 偏好对齐 | 待补充 |
| `trainer/train_ppo.py` / `train_grpo.py` | 强化学习对齐 | 待补充 |
| `trainer/train_distillation.py` | 白盒蒸馏 | 待补充 |
| `trainer/train_agent.py` | Agentic RL | 待补充 |
| `eval_llm.py` | 原生 torch 推理 | 待补充 |
| `scripts/` | Web Demo、OpenAI API、权重格式转换 | 待补充 |

## 学习路线与笔记框架

> 下方为规划中的笔记结构，状态随学习推进更新；笔记正文计划放在 `notes/` 目录。

| 阶段 | 主题 | 计划记录内容 | 状态 |
|---|---|---|---|
| 0 | 环境搭建与推理跑通 | uv 环境、torch/CUDA 验证、模型 forward 冒烟测试 | ✅ 已完成 |
| 1 | 模型结构 | RoPE、GQA、SwiGLU、RMSNorm、MoE 路由、残差连接 | ⬜ 待开始 |
| 2 | Tokenizer 与数据 | 分词器训练、数据格式、样本构造与 padding | ⬜ 待开始 |
| 3 | Pretrain | 损失曲线、学习率调度、warmup、显存与吞吐 | ⬜ 待开始 |
| 4 | SFT | 指令数据构造、chat template、loss mask | ⬜ 待开始 |
| 5 | LoRA | 低秩分解原理、从 0 实现、与全参微调对比 | ⬜ 待开始 |
| 6 | DPO | 偏好对构造、DPO loss 推导与实现 | ⬜ 待开始 |
| 7 | 蒸馏 | 白盒蒸馏流程、teacher/student 对齐 | ⬜ 待开始 |
| 8 | PPO / GRPO | rollout、reward、优势估计、KL 约束 | ⬜ 待开始 |
| 9 | Agent / Tool Use | 工具调用、多轮交互、agentic RL | ⬜ 待开始 |
| 10 | 推理与部署 | `eval_llm.py`、Web Demo、OpenAI API、格式转换 | ⬜ 待开始 |

每篇笔记建议包含：**问题背景 → 代码定位 → 关键公式/实现 → 动手实验 → 结论与疑问**。

### 笔记索引（待创建）

| 文件 | 内容 |
|---|---|
| `notes/00-environment.md` | 环境搭建与验证记录 |
| `notes/01-model-architecture.md` | 模型结构逐行解读 |
| `notes/02-tokenizer-data.md` | Tokenizer 与数据管线 |
| `notes/03-pretrain.md` | 预训练实验记录 |
| `notes/04-sft.md` | SFT 实验记录 |
| `notes/05-lora.md` | LoRA 原理与实验 |
| `notes/06-dpo.md` | DPO 原理与实验 |
| `notes/07-distillation.md` | 蒸馏实验 |
| `notes/08-rl.md` | PPO / GRPO 实验 |
| `notes/09-agent.md` | Agent 与工具调用 |
| `notes/10-inference-deploy.md` | 推理与部署 |

## 实验记录

| 日期 | 实验 | 命令 / 配置 | 结果 | 备注 |
|---|---|---|---|---|
| 2026-11-27 | 环境验证 | `.venv/bin/python -c "import torch; print(torch.cuda.is_available())"` | `True`，识别 4 张 L40 | 冒烟测试通过 |
|  |  |  |  |  |

## 学习日志

- **2026-11-27** — 用 uv 创建 Python 3.10 环境，安装 torch 2.6.0+cu124；MiniMind 模型 CPU / CUDA forward 冒烟测试通过。
- **2026-11-29** — 建立个人 GitHub 仓库 `minimind-notes`，原始 README 备份为 `README_upstream.md`，重写本 README 作为学习记录框架。

## TODO

- [x] 跑通环境与模型 forward
- [x] 建立个人仓库与学习笔记框架
- [ ] 通读 `model/model_minimind.py`，写出结构笔记
- [ ] 下载数据集与权重，跑通一次推理
- [ ] 跑通一次小规模 Pretrain / SFT
- [ ] 逐阶段补充实验记录与结论

## 许可与致谢

- 本项目代码来自 [jingyaogong/minimind](https://github.com/jingyaogong/minimind)，遵循 **Apache-2.0** 协议，原始版权归原作者所有。
- 感谢原作者及社区贡献者提供的完整开源教程与模型权重。
- 本仓库中的个人笔记与实验记录同样以 Apache-2.0 协议共享；如引用上游内容，请同时保留上游署名。
