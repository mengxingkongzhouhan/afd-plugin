#!/bin/bash
# ============================================================================
# run_ffn.sh  ——  只启动 FFN 角色（F）
# 用法：./run_ffn.sh
# 说明：前台运行，Ctrl+C 只停这一个角色，不影响 Attention
#       Async CAM 要求先起 Attention，再起本脚本
# ============================================================================
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/afd_common.sh"

# ---- 组装 FFN 专属参数 ----
F_ARGS=("${COMMON_ARGS[@]}" --enable-ep-weight-filter)

# 图模式：FFN FULL（target 与 draft 共用一份合并权重表）
if [ "$USE_F_GRAPH" = 1 ]; then
    F_ARGS+=(--compilation-config '{"cudagraph_mode":"FULL"}')
fi

# 投机推理（DSpark）：F 侧保持 eager
if [ "$USE_SPEC" = 1 ]; then
    F_ARGS+=(--speculative-config "$F_SPEC")
fi

echo "================================================================"
echo "🚀 FFN"
echo "   卡: $F_DEVICES   DP=$NUM_F (EP=$NUM_F)  TP=1"
echo "   端口: $F_PORT   AFD: $IP:$AFD_PORT"
echo "   日志: $LOG_DIR/ffn.log"
echo "================================================================"
echo

exec env ASCEND_RT_VISIBLE_DEVICES="$F_DEVICES" VLLM_PLUGINS=ascend,afd \
vllm serve "$MODEL" "${F_ARGS[@]}" \
  --port "$F_PORT" \
  --data-parallel-rpc-port "$F_RPC" \
  --tensor-parallel-size 1 \
  --data-parallel-size "$NUM_F" \
  --all2all-backend flashinfer_all2allv \
  --additional-config "{
    \"enable_cpu_binding\":false,
    \"enable_force_eplb\":false,
    \"multistream_dsv4_dsa_overlap\":false,
    \"afd\":{
      \"role\":\"ffn\",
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
  > >(tee -a "$LOG_DIR/ffn.log") 2>&1
