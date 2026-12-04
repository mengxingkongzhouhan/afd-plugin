---
title: EPLB
kind: module
status: draft
owners:
  - "@hsliuustc0106"
primary_code_paths:
  - "afd_plugin/eplb/**"
related_code_paths:
  - "afd_plugin/connectors/npu/async_cam.py"
  - "afd_plugin/connectors/npu/async_cam_runtime/**"
  - "afd_plugin/model_executor/ffn/npu/remote.py"
  - "afd_plugin/v1/worker/npu/async_ffn_model_runner.py"
  - "afd_plugin/model_executor/ffn/npu/expert_weights.py"
validation_paths:
  - "tests/unit/eplb/test_*.py"
  - "tests/npu/test_afd_async_layered_w8a8.py"
depends_on:
  - "plugin_boundary.md"
  - "ffn_runtime.md"
  - "connector_contracts.md"
upstream_refs:
  - "vLLM vllm.distributed.eplb.policy (rebalance_experts)"
  - "vLLM vllm.distributed.eplb.rebalance_execute.rearrange_expert_weights_inplace"
  - "vLLM-Ascend vllm_ascend.distributed.eplb.tensor_ops.build_expert_replica_routing_table"
last_reviewed: 2026-12-02
---

# EPLB in AFD

## Scope

Dynamic expert-parallel load balancing for the Ascend Async CAM path
(`CAMAsyncAFDConnector`) with layered or Mega FFN compute. GPU connectors, the
synchronous `CAMP2pAFDConnector`, elastic EP and sequence-parallel MoE stay out
of scope and keep rejecting `--enable-eplb`.

## Why it was rejected

Three guards are explicit and easy to relax (`validation.py:238-243`,
`ffn_faas/platforms/npu/settings.py:40-44`, `v4_weights.py:89-93`). The real
constraint is the CAM routing contract:

```text
afd_async_dispatch_send.h:199   dstRankId = attnRankNum_ + expertId / expertNumPerMoe_
afd_async_dispatch_send.cpp:98  expertNum = routeExpertNumPerMoe * moeRankNum
```

The operator addresses global physical slot `p` as rank `p // slots_per_rank`,
with the same slot count on every FFN rank. That is compatible with EPLB as long
as a rebalance only *permutes slot contents* and never changes
`slots_per_rank`; the pull window, the CAM operators and the captured FFN graph
all keep their shape. `validate_native_expert_map` must then compare against the
placement rather than against contiguous placement.

## Placement contract

`afd_plugin/eplb/placement.py` owns the only state both roles must agree on:

```text
physical_to_logical[layer][slot] = logical expert in global physical slot slot
rank(slot) = slot // slots_per_rank          (CAM contract)
```

Both roles start from `initial_placement()`, which reproduces vLLM's linear
initial map, so the first rebalance moves no bytes. Every plan is validated
before use: full coverage, no duplicate expert inside one rank, and a divisible
physical count. `logical_to_physical()` and `replica_counts()` are derived from
the same object, so the routing table and the weight move can never disagree.

The placement is also the FFN weight loader's `expert_map` source: slot `p`
holds `physical_to_logical[layer][p]`, and the native loader is asked to place
that expert there.

## Roles

| Role | Owns | Never does |
| --- | --- | --- |
| Attention | logical load recording, planning, routing table | weight movement |
| FFN | expert weights, weight movement | routing, load statistics |

Attention records **logical** load where routing happens, so AFD does not need
the physical-load conversion vLLM performs inside its router, and the FFN role
needs no per-step metadata readout (the CAM payload has none).

## Protocol

The rendezvous Store already shared by both roles carries four epoch-scoped
keys (`afd_plugin/eplb/control.py`):

```text
eplb/request/<0>          Attention leader announces epoch e
eplb/parked/<e>/<rank>    Attention rank stopped dispatching
eplb/window/<e>/<rank>    that rank's logical load window (int64 bytes)
eplb/plan/<e>             new placement, published after every rank parked
eplb/applied/<e>/<rank>   FFN rank finished moving weights
```

```mermaid
sequenceDiagram
    participant A0 as Attention leader
    participant A as every Attention rank
    participant F as every FFN rank
    A0->>A: request(e) at a step boundary
    A->>A: park (no dispatch), publish window + parked
    A0->>A0: wait all parked, sum windows, plan
    A0->>F: plan(e)
    F->>F: wait plan, drain the pull window, rearrange rows in place
    F->>A: applied(e) per rank
    A->>A: install routing table in place, resume
```

Ordering gives two invariants:

1. **No token crosses placements.** A rank parks before the plan exists, and F
   moves weights only after every Attention rank parked. The plan is published
   after the move completes on every FFN rank, and Attention installs it only
   after every `applied` key exists.
2. **No shape changes at runtime.** A plan with a different `slots_per_rank`
   is rejected; it would invalidate `afd_mega_pull_init` and the captured
   graph.

Every wait is bounded (`EplbControl.timeout_s`). A member that dies fails the
pair with `TimeoutError` instead of serving a mismatched placement.

## Execution details

- Attention: the routing table is one persistent `[layers, 1024, num_logical]`
  int32 tensor per process. `afd_eplb_route_and_record_`
  (`afd_plugin/eplb/npu/ops.py`) maps `topk_ids` in place and accumulates
  logical counts, so it is captured once and reads live table contents on every
  replay. It follows the `afd_balance_routing_ids_` pattern: `mutates_args`,
  a no-op fake, no host read.
- FFN: `rearrange_expert_weights_inplace` copies rows into the **same**
  storages, so the captured graph keeps its addresses and the startup
  signature (`expert_weights.signature()`) is unchanged. The move runs over the
  FFN-only expert-parallel group, from the FFN receiver thread, after
  `pull_has_active_source()` reports the window drained. vLLM-Ascend rebuilds
  W4A8/W8A8 experts as per-expert lists when EPLB is enabled and deletes the
  stacked tensors, so the FFN role opts out of that layout
  (`_keep_stacked_expert_weights`) and keeps the tensors AFD moves.
- Parking happens at an engine-step boundary: `attention_step()` for Attention
  and after `_complete_graph()` for FFN. Neither runs inside a captured graph.

## Wiring

The hooks touch only the Async CAM path and stay inert unless
`parallel_config.enable_eplb` is set:

| Site | Hook |
| --- | --- |
| `connectors/npu/async_cam.py` | `configure_eplb()` builds the Attention runtime after model load; `attention_step()` parks; `eplb_route_ids()` maps ids |
| `model_executor/ffn/npu/remote.py` | `_cam_gate_topk` invokes the mapping op after routing, before dispatch |
| `v1/worker/npu/attention_model_runner_v2.py` | builds the runtime in `load_model`, after `init_afd_connector` |
| `v1/worker/npu/async_ffn_model_runner.py` | builds `FFNEplbRuntime` after the weight views exist and calls `note_step()` after `session.after_step()` |
| `validation.py` | admits EPLB only for Async CAM and checks the physical-slot topology |
| `ffn_faas/platforms/npu/settings.py`, `environment.py`, `v4_weights.py`, `model.py` | admit AFD-owned EPLB and size the local expert count from the physical slot count |

`build_async_topology` counts `n_routed_experts + num_redundant_experts`, so
`AFDAsyncTopology.expert_per_rank` and the CAM `route_expert_num_per_moe`
address physical slots rather than logical experts. That is also why a plan
with a different `slots_per_rank` is rejected: the pull window and the captured
graph are sized from this number at startup.

## Validation

- `tests/unit/eplb/` covers the placement contract, snapshot compatibility and
  the whole control protocol on CPU without torch or vLLM.
- Device validation needs A3 hardware: a two-layer synthetic model for the
  routing table, and the W8A8/W4A8 layered run for the weight move. Check
  numerics across a rebalance, not only throughput: the placements before and
  after must produce identical outputs for the same batch.
- Do not qualify EPLB with `enable_force_eplb` or
  `AFD_FORCE_BALANCED_TOPK_IDS`; both replace routing with a deterministic
  pattern and invalidate model accuracy.
