# Step5 A3 INT8 Indexer：当前运行源码与双机复现步骤

这是 2026-12-02 从实际运行容器导出的**源码快照**，供在新区域、自己配置的镜像中继续验证。它不是一个已验证全层 GPQA 达标的发布版本，也不是旧 PR #23882 的软件 FP8 实现。

当前路径：完整 BF16 模型权重 → Query/summary 动态 INT8 → Indexer 纯 NPU 小算子组合；GBSA 保持融合。启动固定为 eager，不把历史 graph 测试等同于新环境 graph 已通过。

| 内容 | 位置 |
|---|---|
| 实际 vLLM 源码，包含运行时兼容状态 | `sources/vllm/` |
| 实际 vLLM-Ascend 源码，包含未提交修复 | `sources/vllm-ascend/` |
| 每个源码文件的 SHA256、排除文件清单 | `provenance/source-files.json` |
| 原运行环境版本、Git 元数据、运行文件哈希 | `provenance/runtime-provenance.json` |
| 新环境配置与启动脚本 | `deploy/` |
| 固定的 GPQA 客户端、数据/基准版本清单 | `evaluation/` |

不包含镜像、权重、编译后的 `.so`、设备缓存或账号凭据。上游文件保留各自版权与许可证；许可证见两个源码目录的 LICENSE。原容器 Git HEAD 与实际覆盖后的源码不一致，不能单独 checkout 那两个 HEAD 来复现；以本仓库源码清单为准。为使 Linux 构建脚本可直接运行，导出源码统一了 CRLF→LF；除此之外未修改生产代码。原始字节哈希与换行变更清单另存于 provenance。

**验证边界**：原环境最终 56 项 INT8/Indexer NPU 测试通过；另一台有初始 55 项和最终 consumer 22 项检查记录。全层 BF16 模型在 TP8×PP3、24 个逻辑 NPU 上已完成加载并启动 API，自动容量显示 771200 tokens；第一条生成请求未完成，跨机通信小测试也失败。因此尚无全层生成成功、GPQA 分数或全层吞吐结论。

2026-12-02 已在原区域的独立容器完成源码重编译，并用单机 TP4×PP2 的 4 层随机模型完成真实生成和全部 198 道 GPQA 的短预算流程检查，详见[单机验证报告](validation/single-node-20261202.md)。该检查不代表答题质量通过，也不覆盖跨机通信。以下双机启动流程尚未在新区域执行；新镜像编译、版本等效和实际生成仍须验收。

## 1. 准备两台机器和你自己的镜像

默认示例：两台 A3，每台 **16 个可见逻辑 NPU、每个约 64 GiB**，TP16×PP2。这里计数按 `ASCEND_RT_VISIBLE_DEVICES` 的逻辑设备，不按物理板卡名称。

完整 BF16 权重约 1125.67 GiB，超过一台 16×64 GiB 的设备总容量，不能沿用该完整权重配置做单机全层加载。每台均须能访问同一套完整权重，可以各自存储或挂载共享盘。不要让两台同时编译同一个共享源码目录；推荐各自克隆一份。

原运行环境记录如下，供你准备镜像时对齐：

| 项目 | 原环境 |
|---|---|
| 主机架构 / Python | x86_64 / 3.12.13 |
| CANN | 9.3.0，包括该版本配套 A3 算子包 |
| cann_ops_transformer | 1.0.0，来自配套 CANN 环境；GBSA 直接依赖其 Python 接口 |
| torch / torch-npu | 2.10.0+cpu / 2.10.0.post7 |
| triton-ascend | 3.6.0.post2 |
| transformers / tokenizers | 5.19.0 / 0.23.3 |
| Ray | 2.48.0 |
| numpy / safetensors | 1.26.4 / 0.8.0 |
| vLLM 包版本 | 0.34.0+empty，使用本仓库实际源码 |
| vLLM-Ascend 包版本 | 0.19.1rc2.dev4004+g07fb73958，旧包元数据，不能代替源码身份 |

镜像还需具备这两个源码目录声明的运行依赖、编译工具链、CMake/Ninja、pybind11、setuptools-scm、setuptools-rust 等。构建依赖见各自 `pyproject.toml`。**不要直接无约束安装 vLLM 的全部依赖**：其构建配置声明的 torch 与本次实际 torch 2.10 配套不同；下面使用 `--no-deps --no-build-isolation` 保留你已准备的匹配环境。

2026-12-02 单机实编译发现并补回了初版导出遗漏的 9 个受 Git 管理的构建输入，其中包括 `requirements/build/` 和 abseil/protobuf 的两份 CMake 补丁。请先 `git pull --ff-only`，不要使用初版 `3c0f73d5` 作为新环境构建包。构建入口现在会检查 `cann_ops_transformer` 及关键构建工具。

两台主机先运行：

```bash
uname -m
npu-smi info
cat /usr/local/Ascend/driver/version.info
ip -br addr
```

选用新区域已经打通过跨机 HCCL 的机器，先核对驱动/固件组合、CANN 和设备健康。原两机驱动/固件不一致，不能照抄该差异配置作为已验证组合。主机 IP 能 ping 通、Ray 能组网，都不能代替 NPU 跨机通信通过。

## 2. 拉取代码并准备原始全层权重

两台分别执行（本仓库已公开，可匿名拉取）：

```bash
git clone https://github.com/yeyunu/step5-a3-int8-runtime.git /mnt/step5-a3-int8-runtime
cd /mnt/step5-a3-int8-runtime
python3 deploy/verify_sources.py
cp deploy/deploy.conf.example deploy/deploy.conf
```

权重固定为：

```text
repo:     stepfun-ai/Step-5-Preview-BF16
revision: 7734b7ffac118d70d8398bfa3eb0fab007eb45b1
layers:   92
shards:   28 个 safetensors
```

把完整模型放在 `/mnt/weights/Step-5-Preview-BF16`，或在配置中填你的路径。保留原始 config、tokenizer 和索引文件。不要换成 W8A8/MXFP8、随机减层模型后仍称为这一轮全层验证。若重新下载，可用你环境中的 Hugging Face 客户端固定上述 revision；不要跟随 main。

## 3. 配置 IP、网卡、镜像、路径和卡号

编辑两台的 `deploy/deploy.conf`，以下四项不能保留 REQUIRED：

```bash
HEAD_IP=主节点可被另一台访问的业务IP
WORKER_IP=工作节点可被另一台访问的业务IP
HEAD_IFACE=主节点该IP所在网卡
WORKER_IFACE=工作节点该IP所在网卡
IMAGE=你在新区域配置好的镜像名称或ID
WORK_DIR=/mnt/step5-a3-int8-runtime
MODEL_DIR=/mnt/weights/Step-5-Preview-BF16
```

`HEAD_DEVICES` / `WORKER_DEVICES` 指定已确认空闲的逻辑设备。默认各 16 个，TP16×PP2。若复现上一轮的 24 设备布局，改为：

```bash
HEAD_DEVICES=0,1,2,3,4,5,6,7
WORKER_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
TP=8
PP=3
```

双机参数需要一致；网卡、IP、实际本地路径按各机配置。`PYTHON_BIN_DIR` / `PYTHON_LIB_DIR` 默认空，使用镜像自己的 PATH；如 Python 在自定义位置，填其 bin/lib。`CANN_ENV` / `ATB_ENV` 按镜像内实际路径填写。脚本不替你修改主机驱动。

新区域应放通选定主机之间 Ray/HCCL 使用的端口。配置中的 17479、17481–17486、17500–17699、18479、18765、8000 必须无占用；HCCL 传输还要按该区域实际网络要求配置。只改本任务端口，不停其他人的服务。

## 4. 创建自己的容器并安装当前源码

主节点：

```bash
cd /mnt/step5-a3-int8-runtime
bash deploy/create.sh head
docker exec step5-a3-migrate-head bash /work/deploy/env.sh head \
  bash /work/deploy/build_sources.sh
```

工作节点：

```bash
cd /mnt/step5-a3-int8-runtime
bash deploy/create.sh worker
docker exec step5-a3-migrate-worker bash /work/deploy/env.sh worker \
  bash /work/deploy/build_sources.sh
```

容器名来自 `CONTAINER_PREFIX`，示例使用默认值。脚本只新建容器，若同名已存在会退出。源码从 `/work/sources/` editable 安装，编译自定义扩展；镜像必须提供配套的编译环境和 CANN 算子。catlass 按源码 `.gitmodules` 的固定 commit 获取；其他第三方构建依赖可能也需要联网或提前准备。

构建脚本会确认 vLLM 与 vLLM-Ascend 实际导入本仓库源码，不是镜像里另一份安装。若 `SOC_VERSION` 自动检测失败，用该机真实型号设置，不盲抄另一台的子型号。**此源码重建流程尚未在新镜像执行过**，首次构建如报缺依赖，应记录错误并补齐该镜像；不要绕过后直接跑 GPQA。

构建成功后，两台分别运行下面的运行环境检查（工作节点把两处 `head` 改为 `worker`）：

```bash
docker exec step5-a3-migrate-head bash /work/deploy/env.sh head \
  python /work/deploy/preflight.py --stage runtime --model /model \
  --output /work/results/runtime-preflight-01.json
```

它检查实际导入位置、自定义扩展能否加载、GBSA Python 接口，以及模型主索引引用的所有分片头、索引对应关系和数据边界。此 revision 的目录共有 28 个 safetensors 文件，主索引实际引用其中 26 个，不能把两者混为同一数量。它不执行推理、不做完整权重数据哈希，也不能证明设备算子或跨机通信正常。

## 5. 先测跨机通信，不加载模型

在两个终端接近同时启动；每台先只使用所选设备列表的第一个逻辑设备：

```bash
# 主节点终端
docker exec step5-a3-migrate-head bash /work/deploy/env.sh head \
  bash /work/deploy/comm.sh head 1
```

```bash
# 工作节点终端
docker exec step5-a3-migrate-worker bash /work/deploy/env.sh worker \
  bash /work/deploy/comm.sh worker 1
```

所有 rank 必须输出 `ALL PASS`，且退出码为 0。检查包括 AllReduce、AllGather、Broadcast、跨机 Send/Recv。它是正确性筛查，不是完整带宽或拓扑验收。

默认 16+16 布局再将两条命令最后的 `1` 同时改成 `16`，覆盖全部参与设备。24 设备不对称布局不能用这个对称 torchrun 脚本直接测 8+16；应先做 1+1 筛查，再用该区域的 HCCL 工具覆盖计划使用的全部设备与链路。

通信失败先处理通信，不加载 1.1 TiB 权重等待同一错误。此脚本有有限超时，只终止自己拉起的测试进程。

## 6. 建立 Ray 集群

先主节点，再工作节点：

```bash
# 主节点
docker exec step5-a3-migrate-head bash /work/deploy/env.sh head \
  bash /work/deploy/ray.sh head
```

```bash
# 工作节点
docker exec step5-a3-migrate-worker bash /work/deploy/env.sh worker \
  bash /work/deploy/ray.sh worker
```

主节点检查：

```bash
docker exec step5-a3-migrate-head bash /work/deploy/env.sh head ray status
```

应有两个活动节点，总 NPU 资源数为 32（或你配置的 24）。启动模型后还需核对服务日志中的 TP/PP rank 分布，不能只看到总资源数就认为布局正确。

## 7. 启动全层服务

默认先使用 131072 的上下文上限、16 个序列、1024 prefill batch tokens、显存利用率 0.90，便于先排除功能问题；这足以容纳本轮 65536 输出预算加 GPQA prompt。

```bash
# 主节点
docker exec -d step5-a3-migrate-head bash /work/deploy/env.sh head \
  bash /work/deploy/serve.sh first-128k
tail -f /mnt/step5-a3-int8-runtime/logs/server-first-128k.log
```

另一个主节点终端：

```bash
source /mnt/step5-a3-int8-runtime/deploy/deploy.conf
curl --noproxy '*' "http://$HEAD_IP:$API_PORT/v1/models"
```

记录返回的实际 `max_model_len`。`Application startup complete` 与 `/v1/models` 正常，只代表服务启动，下一步必须完成真实生成。

启动命令的核心为：

```text
vllm serve /model
--dtype bfloat16
--load-format safetensors --safetensors-load-strategy lazy
--tensor-parallel-size 16 --pipeline-parallel-size 2
--distributed-executor-backend ray
--max-model-len 131072 --max-num-seqs 16 --max-num-batched-tokens 1024
--block-size 128 --gpu-memory-utilization 0.90
--enable-chunked-prefill --disable-prefix-caching --enforce-eager
--generation-config vllm --seed 431 --reasoning-parser step5
```

完整命令保存在 `results/server-first-128k/command.txt`，配置也会归档。

## 8. 先得到一个正确的实际回答，再测长历史

```bash
source /mnt/step5-a3-int8-runtime/deploy/deploy.conf
docker exec step5-a3-migrate-head bash /work/deploy/env.sh head \
  env ASCEND_RT_VISIBLE_DEVICES= TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  python /work/deploy/smoke_api.py \
  --base-url "http://$HEAD_IP:$API_PORT" \
  --output /work/results/smoke-first-128k --timeout 1800
```

脚本顺序执行：`7+8` 短问题；超过 4096 tokens 的历史中找回 `48217`。要求 final content 非空、包含对应答案、没有以 `length` 结束；原始请求、响应、耗时保留在独立结果目录。这个小检查不代表模型质量达标。

若短请求仍卡住，保存服务日志和具体报错，不能把连接关闭解释成“模型输出为空”。若 1024 输出预算耗尽，则该 smoke 未通过，应记录截断并单独分析，不删除记录。

## 9. 如需尽可能大上下文，在正式 GPQA 前单独验证

先停止本任务的两个容器，保留结果：

```bash
# 分别在对应主机执行，只操作本任务容器
docker stop step5-a3-migrate-head
docker stop step5-a3-migrate-worker
```

两台配置将 `MAX_MODEL_LEN=-1`，再各自 `docker start` 本任务容器，按第 6 步重新启动 Ray，然后用新 attempt（例如 `auto-context`）启动服务，并用新输出目录重跑 smoke。

`-1` 表示让当前 vLLM 进行容量探测；以新服务实际返回为准。旧 24 设备布局曾返回 771200，但新区域不保证相同，也不代表一个这么长的真实请求已经验证通过。增加上下文不等于增加每题实际生成长度。确定配置后再固定一次完整 GPQA，不按答题结果挑选配置或重抽答案。

## 10. 准备并运行 GPQA Diamond 198 题

主节点安装隔离客户端（需要访问清单中的公开下载源，或提前放置同哈希归档）：

```bash
docker exec step5-a3-migrate-head bash /work/deploy/env.sh head \
  bash /work/evaluation/install.sh
```

固定 AISBench commit 为 `4aa5cc85db09c3b1d8dbf9177af33d0f42032fa4`；脚本验证原始 198 题数据和关键评分代码哈希。客户端在独立 venv，禁止自动加载 NPU 后端。

先做离线 prompt/tokenizer 检查。把 `ACTUAL_CONTEXT` 换成 `/v1/models` 返回的整数（初始配置通常是 131072），不要把 `-1` 传给评测脚本：

```bash
source /mnt/step5-a3-int8-runtime/deploy/deploy.conf
ACTUAL_CONTEXT=131072
docker exec step5-a3-migrate-head bash /work/deploy/env.sh head \
  bash /work/deploy/client.sh python /work/evaluation/run_gpqa.py \
  --host-ip "$HEAD_IP" --host-port "$API_PORT" --model-path /model \
  --model-context "$ACTUAL_CONTEXT" --max-out-len 65536 \
  --batch-size 4 --seed 431 --retry 1 --request-timeout 21600 \
  --output /work/results/gpqa-offline-01 --offline-preflight
```

通过后再发起正式完整 198 题，使用不同输出目录：

```bash
docker exec step5-a3-migrate-head bash /work/deploy/env.sh head \
  bash /work/deploy/client.sh python /work/evaluation/run_gpqa.py \
  --host-ip "$HEAD_IP" --host-port "$API_PORT" --model-path /model \
  --model-context "$ACTUAL_CONTEXT" --max-out-len 65536 \
  --batch-size 4 --seed 431 --retry 1 --request-timeout 21600 \
  --output /work/results/gpqa-formal-01 --execute
```

这里并发 4、每请求超时 21600 秒是新区域的初始评测计划，尚无全层吞吐数据证明该超时足够；正式开始前可以根据 smoke/非 GPQA 性能测试统一调整。请求使用 `reasoning_effort=high`、temperature=1、top_p=0.95、seed=431、每题一次。保持原始失败/空答案/截断记录，不从 reasoning 中补答案，不选择性重试已答题目。

最终检查：

```bash
cat /mnt/step5-a3-int8-runtime/results/gpqa-formal-01/audit.json
```

必须完整覆盖 198 题、评分与原始响应审计一致，目标至少 **184/198 = 92.9293%**。183 题不达标。原始响应、最终答案、截断数与空 final content 都要保留。公开 A5 配置和本次 A3 BF16权重+INT8 Indexer 不同，达到该门槛也不能单独证明跨精度无损。

## 当前适配文件入口

- `sources/vllm-ascend/vllm_ascend/ops/triton/step5/quantization.py`：INT8 量化及 scale。
- `sources/vllm-ascend/vllm_ascend/ops/triton/step5/indexer_qkz_norm_rope.py`：Indexer Q 生产逻辑。
- `sources/vllm-ascend/vllm_ascend/ops/triton/step5/summary_update.py`：summary 的 INT8 code/scale 写入。
- `sources/vllm-ascend/vllm_ascend/models/step5/ops/indexer_region_score.py`：拆分 Indexer，4096-region 分块。
- `sources/vllm-ascend/vllm_ascend/models/step5/sparse_attention.py`：生产消费衔接及 eager 有效长度边界。
- `sources/vllm-ascend/vllm_ascend/models/step5/cache_config.py`：INT8 summary 缓存和 PP 页平面布局。
- `sources/vllm-ascend/vllm_ascend/models/step5/model.py`：继承 core 的跨 PP residual buffer 分配。
- `sources/vllm-ascend/vllm_ascend/patch/worker/patch_deepseek_v2.py`、`patch/platform/patch_fused_moe.py`：保留运行环境接口兼容状态。

旧 FP8 软件编码和旧融合 Indexer 实验文件可能仍存在于原运行源码树中；文件存在不代表当前 A3 INT8 分支调用它们。这个仓库保存的是可核对的运行源码快照，并未把全部历史文件整理成一个待上游合入的最小 PR。

另附两项本地新增 CPU 测试文件（含多个测试用例），清单见 `provenance/additional-local-tests.json`；它们不改变冻结的生产源码。
