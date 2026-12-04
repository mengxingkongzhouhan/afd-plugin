#!/bin/bash
# ============================================================================
# afd_common.sh  ——  Attention / FFN 两个启动脚本的公共配置
# 被 run_attention.sh / run_ffn.sh 通过 source 引入，不单独执行
# ============================================================================

# ============================ 只改这一段 ============================
MODEL=/home/s00868307/DeepSeek-V4-Flash-0731-w8a8
IFACE=enp196s0f0                    # 通信网卡名
IP=120.9.10.37                # 该网卡的 IP
export REPO=/workspace/afd-plugin                  # AFD 仓库根目录
# ====================================================================

# ---- EPLB ----
export USE_EPLB=1
# (E + R) 必须能被 NUM_F 整除；DSV4-Flash E=256, F=8 → R=8
export EPLB_CONFIG='{"num_redundant_experts":8,"step_interval":1000,"use_async":false}'


# ---- 卡分配：Attention 前 8，FFN 后 8 ----
export A_DP=2
export A_TP=4
export NUM_A=$((A_DP * A_TP))                     # 8
export A_DEVICES=0,1,2,3,4,5,6,7
export NUM_F=8
export F_DEVICES=8,9,10,11,12,13,14,15

# ---- 端口 ----
export A_PORT=7100
export A_RPC=17100
export F_PORT=7101
export F_RPC=17101
export AFD_PORT=12499

# ---- 开关 ----
export USE_SPEC=1          # 1=DSpark 投机（模型需有 mtp 层 + ptd_token_id）
export USE_A_GRAPH=1       # 1=Attention 开图（FULL_DECODE_ONLY）
export USE_F_GRAPH=1       # 1=FFN 开 FULL 图
export USE_DUMMY=0         # 1=随机权重，秒级启动，只验证链路
export SPEC_TOKENS=5

# ---- 权重加载策略 ----
#   lazy   : 本地盘推荐（mmap，按需读）
#   eager  : NFS/网络盘推荐（整文件读进内存，避免随机读）
#   prefetch: 网络盘可选（后台线程预热 page cache）
export LOAD_STRATEGY=eager

# ---- AFD 会合超时（秒）：A 加载完会等 F，默认 120 太短 ----
export AFD_TIMEOUT_S=7200

# ============================ 日志 ============================
export LOG_DIR=${LOG_DIR:-/home/g30074156/afd/log/$(date +%m%d)}
mkdir -p "$LOG_DIR" || { echo "❌ 无法创建日志目录: $LOG_DIR"; exit 1; }
echo "📁 日志目录: $LOG_DIR"

# ============================ 前置检查 ============================
if [ ! -d "$REPO" ]; then
    echo "❌ REPO 不存在: $REPO"
    exit 1
fi
if [ ! -f "$MODEL/config.json" ]; then
    echo "❌ 模型路径不对（找不到 config.json）: $MODEL"
    exit 1
fi

cd "$REPO" || exit 1
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

# ============================ 运行时环境 ============================
# 以下取自仓库 16 卡 async CAM E2E 的验证环境
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export AFD_FORCE_SPAWN_MULTIPROCESSING=1
export HCCL_BUFFSIZE=4096
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=2000
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export AFD_FORCE_BALANCED_TOPK_IDS=0
export AFD_CAM_OP_IO_LOG=0
export AFD_ASYNC_MOE_LAYOUT_LOG=0
export VLLM_ASCEND_ENABLE_FLASHCOMM1=0
export BATCH_SIZE_FACTOR=0.00390625

export HCCL_SOCKET_IFNAME="$IFACE"
export GLOO_SOCKET_IFNAME="$IFACE"
export TP_SOCKET_IFNAME="$IFACE"
export HCCL_IF_IP="$IP"

# ============================ AFD 算子 vendor ============================
OPP=$(python3 -c 'from pathlib import Path; import afd_plugin; print(Path(afd_plugin.__file__).resolve().parent / "_cann_ops_custom/vendors/afd-plugin")')
if [ ! -d "$OPP" ]; then
    echo "❌ 找不到 AFD vendor 目录: $OPP"
    echo "   请先在 $REPO 执行 AFD_BUILD_ASCEND_OPS=1 pip install -e . --no-deps"
    exit 1
fi
export ASCEND_CUSTOM_OPP_PATH="$OPP${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export AFD_CUST_OPAPI_LIB_PATH="$OPP/op_api/lib/libcust_opapi.so"
export LD_LIBRARY_PATH="$OPP/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# ============================ 加载参数 ============================
if [ "$USE_DUMMY" = 1 ]; then
    LOAD_ARGS=(--load-format dummy)
else
    LOAD_ARGS=(--safetensors-load-strategy "$LOAD_STRATEGY")
    # 网络盘：多 rank 打乱读取顺序，降低 IO 撞车
    case "$LOAD_STRATEGY" in
        eager|prefetch) LOAD_ARGS+=(--shuffle-safetensors-files) ;;
    esac
fi

# ============================ 公共启动参数 ============================
COMMON_ARGS=(
  --host 0.0.0.0 --served-model-name dsv4 --api-server-count 1
  --enable-expert-parallel --seed 1024
  --max-model-len 4096 --max-num-batched-tokens 512 --max-num-seqs 4
  --block-size 128 --gpu-memory-utilization 0.85 --quantization ascend
  --attention_config.indexer_kv_dtype int8 --tokenizer-mode deepseek_v4
  --trust-remote-code --no-enable-prefix-caching --enable-chunked-prefill
  --no-disable-hybrid-kv-cache-manager
  "${LOAD_ARGS[@]}"
)

if [ "$USE_EPLB" = 1 ]; then
    COMMON_ARGS+=(--enable-eplb --eplb-config "$EPLB_CONFIG")
fi

# ============================ 假 P：decode-bench KV 连接器 ============================
# 只挂 Attention；FFN 不需要 kv-transfer-config
KV_CONFIG='{"kv_connector":"AFDDecodeBenchConnector","kv_connector_module_path":"tools.benchmarks.decode_bench","kv_role":"kv_both","kv_connector_extra_config":{}}'

# ============================ 投机配置 ============================
A_SPEC="{\"method\":\"dspark\",\"model\":\"$MODEL\",\"num_speculative_tokens\":$SPEC_TOKENS,\"enforce_eager\":false}"
F_SPEC="{\"method\":\"dspark\",\"model\":\"$MODEL\",\"num_speculative_tokens\":$SPEC_TOKENS,\"enforce_eager\":true}"

# ============================ CANN 环境 ============================
[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ] && source /usr/local/Ascend/ascend-toolkit/set_env.sh
[ -f /usr/local/Ascend/nnal/atb/set_env.sh ] && source /usr/local/Ascend/nnal/atb/set_env.sh

echo "   模型: $MODEL"
echo "   dummy=$USE_DUMMY  spec=$USE_SPEC  A_graph=$USE_A_GRAPH  F_graph=$USE_F_GRAPH  load=$LOAD_STRATEGY"
echo "   AFD 超时: ${AFD_TIMEOUT_S}s"
