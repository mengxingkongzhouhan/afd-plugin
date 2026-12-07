---
title: EPLB
kind: module
status: draft
owners:
  - "@hsliuustc0106"
primary_code_paths:
  - "afd_plugin/eplb/**"
related_code_paths:
  - "afd_plugin/v1/worker/npu/ffn_model_runner.py"
  - "afd_plugin/model_executor/ffn/remote.py"
  - "afd_plugin/validation.py"
validation_paths:
  - "tests/unit/eplb/test_ffn.py"
  - "tests/unit/config/test_validation.py"
depends_on:
  - "plugin_boundary.md"
  - "ffn_runtime.md"
  - "model_integration.md"
upstream_refs:
  - "vLLM vllm/v1/worker/gpu/eplb_utils.py (EPLBController)"
  - "vLLM vllm/distributed/eplb/eplb_state.py (EplbState)"
  - "vLLM-Ascend vllm_ascend/worker/v2/eplb.py (AscendEPLBController)"
last_reviewed: 2026-12-07
---

# EPLB in AFD

## Scope

Dynamic expert-parallel load balancing for the FFN role of the synchronous
`CAMP2pAFDConnector` deployment with `compute_gate_on_attention=false`.
`--enable-eplb` stays rejected everywhere else: Async CAM and Mega force the
gate onto Attention, GPU connectors keep static expert placement, and the
standalone FFN service (`ffn_faas`) runs no rebalance loop.

## Why the loop lives on the FFN role

EPLB needs three things to sit in one process: the routing that picks logical
experts, the expert weights that move between physical slots, and the
expert-parallel group that carries the move.

With the gate on FFN, all three are already there. The FFN role computes
`topk_ids` itself, owns every routed expert, and its `get_ep_group()` *is* the
FFN world. A rebalance is then an ordinary single-process operation, exactly as
in a non-disaggregated vLLM instance, and the Attention role never learns that
a placement changed: it ships activations and receives the combined output.

With the gate on Attention the ids are decided before dispatch, so they encode
the placement the Attention role believed in. A new placement could never reach
them without a cross-role protocol that stops dispatch, publishes a plan and
resumes — a protocol that had to keep the CAM operators, the pull window and
the captured Attention graph consistent. `--enable-eplb` therefore requires
`compute_gate_on_attention=false` instead of paying for that handshake.

## The lifecycle AFD supplies

vLLM drives EPLB from `GPUModelRunner`. AFD's FFN role is a connector-driven
worker with its own runner, so nothing built the native state. That is the whole
gap `afd_plugin/eplb/ffn.py` fills.

| Hook | Where | What it does |
| --- | --- | --- |
| `prepare_load()` | `load_model()` before the loader | builds the native state: load window, physical/logical maps, transfer buffer |
| `register(model)` | `load_model()` after quantization | registers the role-local MoE layers and their per-expert weight views, then starts the async transfer loop when the config uses one |
| `begin_forward(tokens)` | `execute_model()` before the launch or replay | publishes the real token count the router needs to scale its load recording |
| `finish_forward()` | `execute_model()` after the launch or replay | folds the recorded load into the window and runs the rebalance when the step interval elapsed |
| `finish_forward(is_dummy=True)` | after `capture_model()` | discards the load a warmup or capture pass recorded, without stepping the window |

A capture pass runs the real routing, so it records load like a serving step.
The hooks therefore publish the token count before `capture_model()` and drop
the recorded load with a dummy step afterwards, matching how vLLM captures and
then discards its dummy run. The captured graph keeps the recording ops and
reads the live scalar on every replay.

`ffn.py` only owns that lifecycle. The policy, the communicator, the load
recording inside the router, the routing table and the in-place row move stay
native vLLM-Ascend code:

- `AscendEPLBController` builds `AscendEplbState`, which selects the configured
  policy and the Ascend communicator. Revisions without the wrapper fall back to
  vLLM's `EPLBController`; the Ascend patches then own the communicator inside
  the upstream class.
- The router records per-layer load into a device tensor while it routes, so no
  host read happens inside the captured FFN graph.
- `rearrange_expert_weights_inplace` copies rows into the **same** storages, so
  the captured graph keeps its addresses and `expert_weight_signature()` is
  unchanged across a rebalance.
- The physical/logical maps and the routing table are device tensors the router
  reads on every replay, so a new placement takes effect without a recapture.

## Constraints

`validate_afd_eplb_topology` (`validation.py`) admits EPLB only when all of the
following hold, and `build_expert` repeats the gate-side rule for the
parameter-free Attention container:

- connector is `CAMP2pAFDConnector` and `compute_gate_on_attention=false`;
- static expert parallelism: `enable_expert_parallel=true`,
  `enable_elastic_ep=false`, `use_sequence_parallel_moe=false`;
- `n_routed_experts + num_redundant_experts` divides by `num_ffn_ranks`, so
  every FFN rank owns the same number of physical slots;
- FFN `tensor_parallel_size=1`: the move transfers whole expert rows, and a
  TP-sharded expert would move a partial tensor.

Redundancy is EPLB-only. `num_redundant_experts` without `--enable-eplb` is
rejected by the NPU validator and again by `build_expert`: the extra physical
slots carry no route unless the FFN-owned placement puts one there, so the
deployment would load memory it can never use. The rule holds for either gate
placement; gate-on-FFN is where redundancy became admissible, not where it
became independent of EPLB.

The FFN role expresses its expert ranks as data parallelism, so a 2F deployment
runs `--data-parallel-size 2 --tensor-parallel-size 1 --enable-expert-parallel`
and `expert_parallel_size` is the FFN world. That single group is what a
rebalance collects over, and the connector keeps every rank in step by driving
the same layer and ubatch every step (`CAMRoutedModel` asserts
`get_ep_group().world_size == num_ffn_ranks` for the same reason). Data
parallelism on the FFN role therefore does not create independent MoE replicas
that could drift apart.

`--enable-eplb` goes to the **FFN role only**. It is a global
`ParallelConfig` field, and the Attention runner inherits vLLM-Ascend's MRV2
lifecycle, which registers a model's MoE layers after loading; AFD's Attention
MoE is a parameter-free transfer shell, so that registration has no expert
views to collect. The Attention container therefore stays out of EPLB mode,
declares `supports_eplb` for the case where the flag is shared anyway, and is
never asked to move anything.

A minimal FFN-side launch addition:

```bash
--enable-eplb \
--eplb-config '{"num_redundant_experts": 0, "step_interval": 100, "window_size": 50}'
```

`(n_routed_experts + num_redundant_experts)` must divide by the FFN rank count.
Redundancy is optional: with `num_redundant_experts = 0` the policy still
permutes which logical expert lives on which FFN rank and balances the
per-rank totals; it just cannot split one hot expert across ranks. A positive
count replicates the hottest experts at the cost of `(E + R) / F` expert slots
per rank. vLLM's `None` default only makes the physical count divisible, which
is zero whenever `E` already divides by the FFN rank count.

## Validation

- `tests/unit/eplb/test_ffn.py` covers the lifecycle on CPU with a fake
  controller: inert before registration, the four hook delegations, a failed
  registration, and the Ascend/upstream controller selection.
- `tests/unit/config/test_validation.py` covers the admission rules, including
  gate-on-Attention, FFN TP/DP, indivisible physical counts and SP MoE.
- Device validation needs A3 hardware. Check numerics across a rebalance, not
  only throughput: the placements before and after must produce identical
  outputs for the same batch.
- Do not qualify EPLB with `enable_force_eplb` or
  `AFD_FORCE_BALANCED_TOPK_IDS`; both replace routing with a deterministic
  pattern and invalidate model accuracy.
