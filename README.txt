2026-12-04 06:28:57,882 - WARNING - NPUGRAPH DFX common causes: default stream, CPU ops, multi-device tensors, dynamic control flow on tensor values
2026-12-04 06:28:57,882 - WARNING - NPUGRAPH DFX common causes: default stream, CPU ops, multi-device tensors, dynamic control flow on tensor values
2026-12-04 06:28:57,882 - WARNING - NPUGRAPH DFX common causes: default stream, CPU ops, multi-device tensors, dynamic control flow on tensor values
2026-12-04 06:28:57,882 - WARNING - NPUGRAPH DFX common causes: default stream, CPU ops, multi-device tensors, dynamic control flow on tensor values
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223] WorkerProc hit an exception.
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223] Traceback (most recent call last):
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/worker/worker.py", line 1105, in compile_or_warm_up_model
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     npugraph_memory_bytes = self.model_runner.capture_model()
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/attention_model_runner_v2.py", line 440, in capture_model
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     result = super().capture_model(profile_only=profile_only)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return func(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/model_runner.py", line 758, in capture_model
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return super().capture_model(profile_only=profile_only)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return func(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/v1/worker/gpu/model_runner.py", line 1171, in capture_model
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     self.cudagraph_manager.capture(
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 226, in capture
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return super().capture(
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/v1/worker/gpu/cudagraph_utils.py", line 847, in capture
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     super().capture(create_forward_fn, progress_bar_desc)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/patch/worker/patch_v2_static_kernel.py", line 39, in capture_with_static_kernels
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return capture(self, create_forward_fn, *args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return func(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/v1/worker/gpu/cudagraph_utils.py", line 537, in capture
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     forward_fn(CUDAGraphMode.NONE)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/v1/worker/gpu/cudagraph_utils.py", line 836, in forward_fn
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     model_output = model(**model_inputs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]                    ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 273, in forward
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return self.original_model(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/models/deepseek_v4/model.py", line 1123, in forward
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     hidden_states = self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/compilation/decorators.py", line 538, in __call__
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return self.forward(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/models/deepseek_v4/model.py", line 978, in forward
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     hidden_states, residual = layer(
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]                               ^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/models/deepseek_v4/model.py", line 798, in forward
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     hidden_states = self.mlp(hidden_states, input_ids=input_ids)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/model_executor/models/npu/deepseek_v4.py", line 237, in forward
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return self.experts(
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/model_executor/ffn/npu/remote.py", line 241, in forward
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     topk_weights, topk_ids = _cam_gate_topk(
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]                              ^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/model_executor/ffn/npu/remote.py", line 148, in _cam_gate_topk
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     _map_eplb_ids(ids, layer_idx)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/model_executor/ffn/npu/remote.py", line 161, in _map_eplb_ids
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     connector.eplb_route_ids(ids, layer_idx)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/connectors/npu/async_cam.py", line 493, in eplb_route_ids
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     torch.ops.vllm.afd_eplb_route_and_record_(
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/_ops.py", line 1209, in __call__
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     return self._op(*args, **kwargs)
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/eplb/npu/ops.py", line 47, in route_and_record_
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]     counts = torch.bincount(logical.reshape(-1), minlength=load.shape[1])
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223] RuntimeError: operator():../torch_npu/csrc/aten/common/LocalScalarDenseNpu.cpp:23 NPU function error: c10_npu::acl::AclrtSynchronizeStreamWithTimeout(copy_stream), error code is 107027
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223] [ERROR] 2026-12-04-06:28:57 (PID:51446, Device:7, RankID:-1) ERR00100 PTA call acl api failed.
(Worker_DP1_TP3_EP7 pid=51446) ERROR 12-04 06:28:58 [multiproc_executor.py:1223] [PID: 51446] 2026-12-04-06:28:57.879.213 Not_Supported(EE1016): Synchronizing a stream failed. Reason: Stream (stream_id=38) during the capture stage is not supported.
