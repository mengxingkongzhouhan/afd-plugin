(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091] WorkerProc failed to start.
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091] Traceback (most recent call last):
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/v1/executor/multiproc_executor.py", line 1057, in worker_main
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     worker = WorkerProc(*args, **kwargs)
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/tracing/otel.py", line 175, in sync_wrapper
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     return func(*args, **kwargs)
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/v1/executor/multiproc_executor.py", line 822, in __init__
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     self.worker.load_model()
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm-ascend/vllm_ascend/worker/worker.py", line 1047, in load_model
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     self.model_runner.load_model()
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/attention_model_runner_v2.py", line 340, in load_model
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     super().load_model(load_dummy_weights, *args, **kwargs)
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/model_runner.py", line 358, in load_model
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     super().load_model(load_dummy_weights, *args, **kwargs)
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/v1/worker/gpu/model_runner.py", line 416, in load_model
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     self.model = model or model_loader.load_model(
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]                           ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/tracing/otel.py", line 175, in sync_wrapper
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     return func(*args, **kwargs)
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/model_executor/model_loader/base_loader.py", line 89, in load_model
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     model = self.create_model(
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]             ^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/model_executor/model_loader/base_loader.py", line 54, in create_model
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     model = initialize_model(
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]             ^^^^^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm-ascend/vllm_ascend/patch/platform/patch_eplb.py", line 940, in _initialize_model
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     return original_init(*args, **kwargs)
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/tracing/otel.py", line 175, in sync_wrapper
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     return func(*args, **kwargs)
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/model_executor/model_loader/utils.py", line 101, in initialize_model
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     model = model_class(vllm_config=vllm_config, prefix=prefix)
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/model_executor/models/npu/deepseek_v4.py", line 709, in __init__
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     super().__init__(vllm_config=vllm_config, prefix=prefix)
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm-ascend/vllm_ascend/models/deepseek_v4/model.py", line 1076, in __init__
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     self.model = self.model_cls(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/compilation/decorators.py", line 403, in __init__
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     old_init(self, *args, **kwargs)
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/model_executor/models/npu/deepseek_v4.py", line 569, in __init__
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     self.start_layer, self.end_layer, self.layers = native.make_layers(
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]                                                     ^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/model_executor/models/utils.py", line 977, in make_layers
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     + get_offloader().wrap_modules(
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/model_executor/offloader/base.py", line 120, in wrap_modules
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     return list(modules_generator)
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]            ^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/model_executor/models/utils.py", line 978, in <genexpr>
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     layer_fn(prefix=f"{prefix}.{idx}") for idx in range(start_layer, end_layer)
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/model_executor/models/npu/deepseek_v4.py", line 571, in <lambda>
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     lambda prefix: AFDDeepseekV4DecoderLayer(
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]                    ^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/model_executor/models/npu/deepseek_v4.py", line 340, in __init__
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     self.mlp = AFDDeepseekV4MoE(
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]                ^^^^^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/model_executor/models/npu/deepseek_v4.py", line 202, in __init__
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     self.experts = build_expert(
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]                    ^^^^^^^^^^^^^
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/model_executor/ffn/remote.py", line 394, in build_expert
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091]     raise RuntimeError(
(Worker_DP0_TP3_EP3 pid=957) ERROR 12-03 11:58:41 [multiproc_executor.py:1091] RuntimeError: Remote MoE does not support Attention-local EPLB (enable_eplb)
(EngineCore_DP0 pid=870) INFO 12-03 11:58:41 [multiproc_executor.py:614] [shutdown] Executor: waiting for worker exit count=4
