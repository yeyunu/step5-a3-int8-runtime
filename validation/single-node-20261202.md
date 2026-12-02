# 2026-12-02 单机验证：独立编译、TP/PP 生成与 GPQA 流程

本次验证针对源代码快照 `b714cf86`，使用原区域一台 A3 的 8 个逻辑 NPU，在独立容器和独立源码目录重新编译。**不代表新区域双机通过，不代表全层模型质量通过。**

## 构建及依赖

- 初版导出遗漏 9 个受 Git 管理的构建输入，实际构建在 CMake 的 abseil 补丁阶段失败。`b714cf86` 已恢复这些文件；修复后 vLLM、vLLM-Ascend 及自定义算子编译安装完成，退出码 0。
- 编译使用已有配套基础镜像及其第三方源码；没有从零重装 CANN，也没有验证全新镜像的依赖下载。第三方 catlass 对齐 `41bf90da655bba3c66d0acd7e00abe33960ecfd6`。
- 运行目录的全部 **14,525** 个冻结源码文件通过 SHA256 清单校验。
- runtime preflight 确认导入的是新编译目录，并通过自定义扩展与 CANN GBSA API 导入检查。
- torch `2.10.0+cpu`、torch-npu `2.10.0.post7`、triton-ascend `3.6.0.post2`、transformers `5.19.0`、Ray `2.48.0`、cann-ops-transformer `1.0.0`。
- 完整 BF16 checkpoint 的索引所引用 26 个分片通过 header、tensor shape/dtype/offset 检查；目录共有 28 个 safetensors。该检查不是完整权重 payload 校验，也不是全层加载验证。

## 实际服务配置

| 配置 | 本次取值 |
|---|---|
| 设备与并行 | 单机 8 个逻辑 NPU，Ray TP4 × PP2 |
| 模型 | 4 层随机权重，`--load-format dummy`；保留原宽度、3 个 SWA 层、1 个 DSA/MoE 层和 352 experts |
| 计算路径 | BF16 模型计算、INT8 Q/summary、纯 NPU 小算子 Indexer、融合 GBSA |
| 执行 | eager；无 speculative/MTP 执行 |
| 容量 | `max-model-len=131072`，`max-num-seqs=4` |
| 调度 | chunked prefill、512 batched tokens、block size 128、关闭 prefix caching |
| 显存预算 | `gpu-memory-utilization=0.50` |

PP 启动及真实生成成功意味着本次形状下的 stage 间数据传递可以执行；**单机 PP 不覆盖跨机 HCCL，也不覆盖目标 TP16 × PP2 的全部通信与张量切分形状。**

## 实际生成

首轮 5 个请求均返回 HTTP 成功和 16 个 completion tokens；测试设置 `ignore_eos=True`，因此预期以 `length` 结束。

| 请求 | 实际输入 tokens | 输出 tokens | 单次耗时（秒） |
|---|---:|---:|---:|
| 短请求 | 29 | 16 | 50.14 |
| 长历史 | 6052 | 16 | 1.69 |
| 跨 4096-region 边界的长输入 | 35035 | 16 | 21.08 |
| 并发短请求 | 34 | 16 | 4.55 |
| 并发长请求 | 6055 | 16 | 4.59 |
| 接近 128K 的输入 | 119035 | 16 | 211.22 |
| 连续 decode | 29 | 512 | 3.75 |

首请求包含冷启动成本。后补的长输入通过但明显更慢，期间一次 worker 栈采样停在 prefill metadata 的设备到主机同步处，不能仅凭一次采样归因性能瓶颈。这些单次耗时不是稳态性能基线，不适用于全层吞吐估计。随机输出为重复内容，落在 reasoning 字段，final content 为空；通过条件仅为实际执行并返回指定 token 数，**没有正确回答的结论**。

## GPQA Diamond 全 198 题流程

使用固定 AISBench `4aa5cc85db09c3b1d8dbf9177af33d0f42032fa4` 及生产评测代码的 prompt、排列、请求记录和评分审计。客户端在隔离环境中执行，原服务依赖元数据未被安装过程修改。离线 tokenizer 检查先通过全部 198 题。

这是独立的流程 smoke：每题仅 16 输出 tokens、并发 4、随机减层权重。正式评测脚本的输出预算要求没有放宽。

| 项目 | 结果 |
|---|---:|
| AISBench 退出码 | 0 |
| 原始响应审计覆盖 | 198/198 |
| 缺失 / 重复 / 失败记录 | 0 / 0 / 0 |
| 总生成 tokens | 3168 |
| final content 为空 | 198 |
| 达到 16-token 上限 | 198 |

完整性审计与官方评分文件一致，流程 PASS。**没有获得有效 GPQA 模型分数，不能与 184/198 的目标比较。**

## 迁移后仍需验证

1. 两节点的驱动/固件/CANN 配套、NPU 可见性及跨机 HCCL；单机结果不能验收另一网络。
2. 目标 TP16 × PP2 的全层权重加载、KV 容量与实际短请求生成。
3. 用真实全层权重得到非空且正确的回答，再按 README 执行完整 GPQA；保留全部失败、空答案和截断。
4. 正式输出预算下的长 decode、并发、模型质量与性能；本次不覆盖 graph、1M 上下文、MTP 或 INT8/FP8 精度等价。

当前可以确认：在已验证的软件栈和上述单机形状下，代码能够独立编译，模型能够真正生成，评测链路能够收齐并审计全部 198 道请求。**不能据此保证双机必然成功或模型达到质量门槛。**

机器可读记录和减层配置见 [single-node-20261202/](single-node-20261202/)。完整构建日志、API 原始请求/响应和 GPQA 逐题记录在本次任务的本地与远端私有证据目录保留；本仓库只发布不含 GPQA 题目的摘要。

测试结束后仅停止本任务容器；容器状态为 `exited`，`npu-smi` 确认已无 NPU 运行进程。
