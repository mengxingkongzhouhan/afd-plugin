(Worker_DP0_EP0 pid=24874) INFO 12-04 02:09:33 [modelslim_config.py:477] Using the vLLM Ascend modelslim Quantization now!
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091] WorkerProc failed to start.
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091] Traceback (most recent call last):
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/v1/executor/multiproc_executor.py", line 1057, in worker_main
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]     worker = WorkerProc(*args, **kwargs)
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/tracing/otel.py", line 175, in sync_wrapper
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]     return func(*args, **kwargs)
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/v1/executor/multiproc_executor.py", line 822, in __init__
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]     self.worker.load_model()
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm-ascend/vllm_ascend/worker/worker.py", line 1047, in load_model
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]     self.model_runner.load_model()
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/async_ffn_model_runner.py", line 146, in load_model
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]     loader.load_model(
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/tracing/otel.py", line 175, in sync_wrapper
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]     return func(*args, **kwargs)
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/model_executor/model_loader/base_loader.py", line 89, in load_model
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]     model = self.create_model(
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]             ^^^^^^^^^^^^^^^^^^
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/model_executor/model_loader/base_loader.py", line 54, in create_model
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]     model = initialize_model(
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]             ^^^^^^^^^^^^^^^^^
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm-ascend/vllm_ascend/patch/platform/patch_eplb.py", line 940, in _initialize_model
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]     return original_init(*args, **kwargs)
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/tracing/otel.py", line 175, in sync_wrapper
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]     return func(*args, **kwargs)
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/model_executor/model_loader/utils.py", line 101, in initialize_model
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]     model = model_class(vllm_config=vllm_config, prefix=prefix)
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/model_executor/models/npu/deepseek_v4.py", line 739, in __init__
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]     super().__init__(vllm_config=vllm_config, prefix=prefix)
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm-ascend/vllm_ascend/models/deepseek_v4/model.py", line 1076, in __init__
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]     self.model = self.model_cls(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/compilation/decorators.py", line 403, in __init__
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]     old_init(self, *args, **kwargs)
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/model_executor/models/npu/deepseek_v4.py", line 605, in __init__
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]     _keep_stacked_expert_weights(self.layers)
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/model_executor/models/npu/deepseek_v4.py", line 514, in _keep_stacked_expert_weights
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]     scheme = cast(AscendFusedMoEMethod, routed.quant_method).quant_method
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091]                   ^^^^^^^^^^^^^^^^^^^^
(Worker_DP3_EP3 pid=24871) ERROR 12-04 02:09:40 [multiproc_executor.py:1091] NameError: name 'AscendFusedMoEMethod' is not defined
