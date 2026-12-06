# 求职材料 · Career materials

[GitHub](https://github.com/wjy-Jerry/PostTrainLab) ·
[Release](https://github.com/wjy-Jerry/PostTrainLab/releases/tag/v0.1.0-rc.1) ·
[Dataset card](../data/CARD.md) · [Model card](MODEL_CARD.md) ·
[实验报告 · Experiment report](experiments.md) · [80 interview questions](interview.md)

## 大模型算法实习 · LLM Algorithm Intern

- 中文：在单张 RTX 4060 Laptop GPU 上完成 Qwen2.5-0.5B 的 BF16 LoRA、NF4 QLoRA 和 DPO。实现多轮 assistant-token loss masking、断点恢复及基于验证损失的 checkpoint 选择，并对 Rank、随机种子和训练量化路径进行对照。
- English: Trained Qwen2.5-0.5B with BF16 LoRA, NF4 QLoRA and DPO on one RTX 4060 Laptop GPU. Implemented assistant-token masking across multi-turn chats, checkpoint recovery and validation-based model selection, then compared rank, seed and quantized-training settings.
- 中文：在冻结的 40 项合成工具任务中，零样本完成 4 项，LoRA 完成 31 项，QLoRA 完成 40 项。QLoRA 训练的 CUDA 峰值分配约下降 19%。
- English: On 40 frozen synthetic tool tasks, the zero-shot, LoRA and QLoRA runs completed 4, 31 and 40 tasks, respectively. NF4 QLoRA lowered peak CUDA training allocation by about 19%.

## 大模型后训练 · LLM Post-Training

- 中文：构建 300/20/40 条可复现工具轨迹，按任务族、工具定义和场景隔离，训练前提交测试集哈希。基于缺失调用、错误参数和无必要调用构造 DPO 样本，追踪偏好准确率、log-probability 和 reward margin，并通过独立任务成功率验证偏好指标的含义。
- English: Built a reproducible 300/20/40 trajectory split with disjoint task families, tool definitions and scenarios. Constructed DPO pairs around missed lookups, wrong arguments and unnecessary calls, and compared preference accuracy and reward margins with independently scored task success.
- 中文：记录 DPO 在 44 个验证偏好对上达到 100% 准确率、完整任务却从 31/40 降至 24/40 的结果，定位纯文本请求触发多余调用的问题。
- English: Documented that DPO reached 100% accuracy on 44 validation preference pairs while task success fell from 31/40 to 24/40, and traced several failures to unnecessary tool calls.

## AI Agent 算法 · AI Agent Algorithms

- 中文：实现 JSON Schema 约束、工具选择和参数正确率、多轮重试、终态任务成功率及拒绝行为评测。比较零样本、少样本、约束解码、SFT 和 DPO，并将模型动作接入 AgentGuard 的确定性工具权限和审计。
- English: Built an evaluation harness for schema validity, tool selection and arguments, recovery across turns, task completion and refusal behavior. Compared prompting, constrained decoding, SFT and DPO, and connected model actions to deterministic AgentGuard authorization and audit.

## AI Infra · AI Infrastructure

- 中文：将 PEFT Adapter 接入 ModelServe 的 OpenAI-compatible 路由，验证原生 GPU SSE、Token 用量及端到端请求耗时。将训练轨迹、显存水位、原始输出及可复现命令归档，并用独立 CPU CI 检查数据和配置完整性。
- English: Served PEFT adapters through ModelServe over a local OpenAI-compatible route. Verified CUDA-backed SSE, token usage and request latency, and archived training traces, memory watermarks and raw outputs alongside a separate CPU CI matrix.

## 技术难点与设计权衡 · Design trade-offs

- 训练数据覆盖多轮工具轨迹。少数模板包含大量数值变体，验证损失和独立任务成功率分别用于观察拟合和迁移。
- 训练和主评测配置分开固定。QC 记录覆盖基础权重哈希、样本分组和输出预算。QLoRA Adapter 在统一 BF16 基础模型上评测，以观察训练量化的影响。
- 正确 JSON 和完成任务需要不同证据。权限、工具执行和审计均由宿主代码控制，模型承担动作生成。
- 单卡逐方法运行可以减少资源干扰。吞吐比较记录真实输出 Token 数、SSE 首段文本、串行条件和测量范围。
