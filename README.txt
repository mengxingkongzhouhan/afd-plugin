Capturing CUDA graphs (FULL):   0%|          | 0/2 [00:00<?, ?it/s]2026-12-04 06:41:44,149 - ERROR - NPUGraph: ERROR — capture failed: RuntimeError: operator():../torch_npu/csrc/aten/common/LocalScalarDenseNpu.cpp:23 NPU function error: c10_npu::acl::AclrtSynchronizeStreamWithTimeout(copy_stream), error code is 107027
[ERROR] 2026-12-04-06:41:44 (PID:60788, Device:2, RankID:-1) ERR00100 PTA call acl api failed.
[PID: 60788] 2026-12-04-06:41:44.144.856 Not_Supported(EE1016): Synchronizing a stream failed. Reason: Stream (stream_id=38) during the capture stage is not supported.
TraceBack (most recent call last):
        rtStreamSynchronizeWithTimeout execution failed, reason=stream is captured[FUNC:FuncErrorReason][FILE:error_message_manage.cc][LINE:76]
, graph_id=281467931425392, stream=<torch_npu.npu.Stream device=npu:2 npu_stream=0xaaab3a3a6390>, pool=((0, 1),), device=2
2026-12-04 06:41:44,149 - ERROR - NPUGraph: ERROR — capture failed: RuntimeError: operator():../torch_npu/csrc/aten/common/LocalScalarDenseNpu.cpp:23 NPU function error: c10_npu::acl::AclrtSynchronizeStreamWithTimeout(copy_stream), error code is 107027
[ERROR] 2026-12-04-06:41:44 (PID:60787, Device:0, RankID:-1) ERR00100 PTA call acl api failed.
[PID: 60787] 2026-12-04-06:41:44.148.013 Not_Supported(EE1016): Synchronizing a stream failed. Reason: Stream (stream_id=38) during the capture stage is not supported.
TraceBack (most recent call last):
        rtStreamSynchronizeWithTimeout execution failed, reason=stream is captured[FUNC:FuncErrorReason][FILE:error_message_manage.cc][LINE:76]
, graph_id=281468540090896, stream=<torch_npu.npu.Stream device=npu:0 npu_stream=0xaaab2b1d4d10>, pool=((0, 1),), device=0
2026-12-04 06:41:44,149 - ERROR - NPUGraph: ERROR — capture failed: RuntimeError: operator():../torch_npu/csrc/aten/common/LocalScalarDenseNpu.cpp:23 NPU function error: c10_npu::acl::AclrtSynchronizeStreamWithTimeout(copy_stream), error code is 107027
[ERROR] 2026-12-04-06:41:44 (PID:60789, Device:3, RankID:-1) ERR00100 PTA call acl api failed.
[PID: 60789] 2026-12-04-06:41:44.145.205 Not_Supported(EE1016): Synchronizing a stream failed. Reason: Stream (stream_id=38) during the capture stage is not supported.
TraceBack (most recent call last):
        rtStreamSynchronizeWithTimeout execution failed, reason=stream is captured[FUNC:FuncErrorReason][FILE:error_message_manage.cc][LINE:76]
, graph_id=281467468216752, stream=<torch_npu.npu.Stream device=npu:3 npu_stream=0xaaab27695370>, pool=((0, 1),), device=3
2026-12-04 06:41:44,149 - WARNING - NPUGRAPH DFX common causes: default stream, CPU ops, multi-device tensors, dynamic control flow on tensor values
2026-12-04 06:41:44,149 - WARNING - NPUGRAPH DFX common causes: default stream, CPU ops, multi-device tensors, dynamic control flow on tensor values
2026-12-04 06:41:44,149 - WARNING - NPUGRAPH DFX common causes: default stream, CPU ops, multi-device tensors, dynamic control flow on tensor values
2026-12-04 06:41:44,149 - ERROR - NPUGraph: ERROR — capture failed: RuntimeError: operator():../torch_npu/csrc/aten/common/LocalScalarDenseNpu.cpp:23 NPU function error: c10_npu::acl::AclrtSynchronizeStreamWithTimeout(copy_stream), error code is 107027
[ERROR] 2026-12-04-06:41:44 (PID:60786, Device:1, RankID:-1) ERR00100 PTA call acl api failed.
[PID: 60786] 2026-12-04-06:41:44.147.600 Not_Supported(EE1016): Synchronizing a stream failed. Reason: Stream (stream_id=38) during the capture stage is not supported.
TraceBack (most recent call last):
        rtStreamSynchronizeWithTimeout execution failed, reason=stream is captured[FUNC:FuncErrorReason][FILE:error_message_manage.cc][LINE:76]
, graph_id=281468271638960, stream=<torch_npu.npu.Stream device=npu:1 npu_stream=0xaaab1c322f10>, pool=((0, 1),), device=1
2026-12-04 06:41:44,149 - WARNING - NPUGRAPH DFX common causes: default stream, CPU ops, multi-device tensors, dynamic control flow on tensor values
Capturing CUDA graphs (FULL):   0%|          | 0/2 [00:02<?, ?it/s]
2026-12-04 06:41:44,227 - ERROR - NPUGraph: ERROR — capture failed: RuntimeError: operator():../torch_npu/csrc/aten/common/LocalScalarDenseNpu.cpp:23 NPU function error: c10_npu::acl::AclrtSynchronizeStreamWithTimeout(copy_stream), error code is 107027
[ERROR] 2026-12-04-06:41:44 (PID:60845, Device:7, RankID:-1) ERR00100 PTA call acl api failed.
[PID: 60845] 2026-12-04-06:41:44.225.687 Not_Supported(EE1016): Synchronizing a stream failed. Reason: Stream (stream_id=38) during the capture stage is not supported.
TraceBack (most recent call last):
        rtStreamSynchronizeWithTimeout execution failed, reason=stream is captured[FUNC:FuncErrorReason][FILE:error_message_manage.cc][LINE:76]
, graph_id=281468001515952, stream=<torch_npu.npu.Stream device=npu:7 npu_stream=0xaaab15c4f640>, pool=((0, 1),), device=7
2026-12-04 06:41:44,227 - WARNING - NPUGRAPH DFX common causes: default stream, CPU ops, multi-device tensors, dynamic control flow on tensor values
2026-12-04 06:41:44,228 - ERROR - NPUGraph: ERROR — capture failed: RuntimeError: operator():../torch_npu/csrc/aten/common/LocalScalarDenseNpu.cpp:23 NPU function error: c10_npu::acl::AclrtSynchronizeStreamWithTimeout(copy_stream), error code is 107027
[ERROR] 2026-12-04-06:41:44 (PID:60844, Device:6, RankID:-1) ERR00100 PTA call acl api failed.
[PID: 60844] 2026-12-04-06:41:44.224.626 Not_Supported(EE1016): Synchronizing a stream failed. Reason: Stream (stream_id=38) during the capture stage is not supported.
TraceBack (most recent call last):
        rtStreamSynchronizeWithTimeout execution failed, reason=stream is captured[FUNC:FuncErrorReason][FILE:error_message_manage.cc][LINE:76]
, graph_id=281468201384560, stream=<torch_npu.npu.Stream device=npu:6 npu_stream=0xaaab275ac080>, pool=((0, 1),), device=6
2026-12-04 06:41:44,228 - WARNING - NPUGRAPH DFX common causes: default stream, CPU ops, multi-device tensors, dynamic control flow on tensor values
2026-12-04 06:41:44,228 - ERROR - NPUGraph: ERROR — capture failed: RuntimeError: operator():../torch_npu/csrc/aten/common/LocalScalarDenseNpu.cpp:23 NPU function error: c10_npu::acl::AclrtSynchronizeStreamWithTimeout(copy_stream), error code is 107027
[ERROR] 2026-12-04-06:41:44 (PID:60835, Device:5, RankID:-1) ERR00100 PTA call acl api failed.
[PID: 60835] 2026-12-04-06:41:44.227.348 Not_Supported(EE1016): Synchronizing a stream failed. Reason: Stream (stream_id=38) during the capture stage is not supported.
TraceBack (most recent call last):
        rtStreamSynchronizeWithTimeout execution failed, reason=stream is captured[FUNC:FuncErrorReason][FILE:error_message_manage.cc][LINE:76]
, graph_id=281467865840048, stream=<torch_npu.npu.Stream device=npu:5 npu_stream=0xaaab28c22b30>, pool=((0, 1),), device=5
2026-12-04 06:41:44,228 - WARNING - NPUGRAPH DFX common causes: default stream, CPU ops, multi-device tensors, dynamic control flow on tensor values
2026-12-04 06:41:44,232 - ERROR - NPUGraph: ERROR — capture failed: RuntimeError: operator():../torch_npu/csrc/aten/common/LocalScalarDenseNpu.cpp:23 NPU function error: c10_npu::acl::AclrtSynchronizeStreamWithTimeout(copy_stream), error code is 107027
[ERROR] 2026-12-04-06:41:44 (PID:60834, Device:4, RankID:-1) ERR00100 PTA call acl api failed.
[PID: 60834] 2026-12-04-06:41:44.227.756 Not_Supported(EE1016): Synchronizing a stream failed. Reason: Stream (stream_id=38) during the capture stage is not supported.
TraceBack (most recent call last):
        rtStreamSynchronizeWithTimeout execution failed, reason=stream is captured[FUNC:FuncErrorReason][FILE:error_message_manage.cc][LINE:76]
, graph_id=281468003776944, stream=<torch_npu.npu.Stream device=npu:4 npu_stream=0xaaab324c97a0>, pool=((0, 1),), device=4
2026-12-04 06:41:44,232 - WARNING - NPUGRAPH DFX common causes: default stream, CPU ops, multi-device tensors, dynamic control flow on tensor values
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223] WorkerProc hit an exception.
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223] Traceback (most recent call last):
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/worker/worker.py", line 1105, in compile_or_warm_up_model
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     npugraph_memory_bytes = self.model_runner.capture_model()
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/attention_model_runner_v2.py", line 440, in capture_model
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     result = super().capture_model(profile_only=profile_only)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return func(*args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/model_runner.py", line 758, in capture_model
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return super().capture_model(profile_only=profile_only)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return func(*args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/v1/worker/gpu/model_runner.py", line 1171, in capture_model
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     self.cudagraph_manager.capture(
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 226, in capture
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return super().capture(
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/v1/worker/gpu/cudagraph_utils.py", line 847, in capture
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     super().capture(create_forward_fn, progress_bar_desc)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/patch/worker/patch_v2_static_kernel.py", line 39, in capture_with_static_kernels
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return capture(self, create_forward_fn, *args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return func(*args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/v1/worker/gpu/cudagraph_utils.py", line 537, in capture
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     forward_fn(CUDAGraphMode.NONE)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/v1/worker/gpu/cudagraph_utils.py", line 836, in forward_fn
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     model_output = model(**model_inputs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]                    ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/aclgraph_utils.py", line 273, in forward
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return self.original_model(*args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/models/deepseek_v4/model.py", line 1123, in forward
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     hidden_states = self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/compilation/decorators.py", line 538, in __call__
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return self.forward(*args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/models/deepseek_v4/model.py", line 978, in forward
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     hidden_states, residual = layer(
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]                               ^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/models/deepseek_v4/model.py", line 798, in forward
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     hidden_states = self.mlp(hidden_states, input_ids=input_ids)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/model_executor/models/npu/deepseek_v4.py", line 237, in forward
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return self.experts(
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return self._call_impl(*args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     return forward_call(*args, **kwargs)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/model_executor/ffn/npu/remote.py", line 274, in forward
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     output = receive()
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]              ^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/connectors/npu/async_cam_runtime/async_cam_dbo.py", line 40, in receive
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     output = connector.recv_ffn_output(
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/connectors/npu/async_cam.py", line 606, in recv_ffn_output
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     output = self._session.combine(ubatch_idx, **args)
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/connectors/npu/async_cam_runtime/async_cam_session.py", line 177, in combine
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     self.check_pull_status()
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/connectors/npu/async_cam_runtime/async_cam_session.py", line 197, in check_pull_status
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]     status = int(self.comm_args.view(torch.int64)[PULL_FAILURE_INDEX].item())
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223]                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223] RuntimeError: operator():../torch_npu/csrc/aten/common/LocalScalarDenseNpu.cpp:23 NPU function error: c10_npu::acl::AclrtSynchronizeStreamWithTimeout(copy_stream), error code is 107027
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223] [ERROR] 2026-12-04-06:41:44 (PID:60788, Device:2, RankID:-1) ERR00100 PTA call acl api failed.
(Worker_DP0_TP2_EP2 pid=60788) ERROR 12-04 06:41:44 [multiproc_executor.py:1223] [PID: 60788] 2026-12-04-06:41:44.144.856 Not_Supported(EE1016): Synchronizing a stream failed. Reason: Stream (stream_id=38) during the capture stage is not supported.
