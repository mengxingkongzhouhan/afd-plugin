#!/bin/bash
# ============================================================================
# run_attention.sh  ——  只启动 Attention 角色（A）
# 用法：./run_attention.sh
# 说明：前台运行，Ctrl+C 只停这一个角色，不影响 FFN
# ============================================================================
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/afd_common.sh"

# ---- 组装 Attention 专属参数 ----
A_ARGS=("${COMMON_ARGS[@]}")

# 图模式：target/draft 都走 FULL_DECODE_ONLY
if [ "$USE_A_GRAPH" = 1 ]; then
    A_ARGS+=(--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,6,20,24]}')
fi

# 投机推理（DSpark）
if [ "$USE_SPEC" = 1 ]; then
    A_ARGS+=(--speculative-config "$A_SPEC")
fi

# 假 P：decode-only 基准连接器
A_ARGS+=(--kv-transfer-config "$KV_CONFIG")

echo "================================================================"
echo "🚀 Attention"
echo "   卡: $A_DEVICES   TP=$A_TP  DP=$A_DP  ranks=$NUM_A"
echo "   端口: $A_PORT   AFD: $IP:$AFD_PORT"
echo "   日志: $LOG_DIR/attention.log"
echo "================================================================"
echo

exec env ASCEND_RT_VISIBLE_DEVICES="$A_DEVICES" VLLM_PLUGINS=ascend,afd \
vllm serve "$MODEL" "${A_ARGS[@]}" \
  --port "$A_PORT" \
  --data-parallel-rpc-port "$A_RPC" \
  --tensor-parallel-size "$A_TP" \
  --data-parallel-size "$A_DP" \
  --all2all-backend allgather_reducescatter \
  --additional-config "{
    \"enable_cpu_binding\":false,
    \"enable_force_eplb\":false,
    \"multistream_dsv4_dsa_overlap\":false,
    \"afd\":{
      \"role\":\"attention\",
      \"connector\":\"CAMAsyncAFDConnector\",
      \"async_dp\":true,
      \"host\":\"$IP\",
      \"port\":$AFD_PORT,
      \"afd_process_group_timeout_s\":$AFD_TIMEOUT_S,
      \"num_attention_ranks\":$NUM_A,
      \"num_ffn_ranks\":$NUM_F,
      \"compute_gate_on_attention\":true,
      \"connector_extra_config\":{\"dynamicQuant\":1,\"attn_ranks_per_dp\":$A_TP, \"ffn_mega_moe\":true}
    }
  }" \
  > >(tee -a "$LOG_DIR/attention.log") 2>&1
