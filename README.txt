(EngineCore_DP5 pid=29318) INFO 12-04 03:35:36 [compilation.py:393] Enabled custom fusions: norm_quant, act_quant
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223] WorkerProc hit an exception.
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223] Traceback (most recent call last):
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/ffn_worker.py", line 162, in start_ffn_server_loop
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]     self.model_runner.initialize_afd_connector()
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/async_ffn_model_runner.py", line 209, in initialize_afd_connector
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]     self._initialize_eplb()
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/async_ffn_model_runner.py", line 396, in _initialize_eplb
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]     self.eplb = FFNEplbRuntime(
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/eplb/npu/runtime.py", line 260, in __init__
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]     raise ValueError("EPLB expert views do not cover every routed layer")
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223] ValueError: EPLB expert views do not cover every routed layer
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223] Traceback (most recent call last):
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/ffn_worker.py", line 162, in start_ffn_server_loop
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]     self.model_runner.initialize_afd_connector()
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/async_ffn_model_runner.py", line 209, in initialize_afd_connector
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]     self._initialize_eplb()
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/async_ffn_model_runner.py", line 396, in _initialize_eplb
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]     self.eplb = FFNEplbRuntime(
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/eplb/npu/runtime.py", line 260, in __init__
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223]     raise ValueError("EPLB expert views do not cover every routed layer")
(Worker_DP6_EP6 pid=29470) ERROR 12-04 03:35:43 [multiproc_executor.py:1223] ValueError: EPLB expert views do not cover every routed layer



(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091] WorkerProc failed to start.
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091] Traceback (most recent call last):
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/v1/executor/multiproc_executor.py", line 1057, in worker_main
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]     worker = WorkerProc(*args, **kwargs)
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/tracing/otel.py", line 175, in sync_wrapper
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]     return func(*args, **kwargs)
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm/vllm/v1/executor/multiproc_executor.py", line 822, in __init__
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]     self.worker.load_model()
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]   File "/vllm-workspace/vllm-ascend/vllm_ascend/worker/worker.py", line 1047, in load_model
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]     self.model_runner.load_model()
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/attention_model_runner_v2.py", line 342, in load_model
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]     self.connector.init_afd_connector()
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/connectors/npu/async_cam.py", line 362, in init_afd_connector
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]     self._session.initialize(f"npu:{self.local_rank}", self.group_name)
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/connectors/npu/async_cam_runtime/async_cam_session.py", line 148, in initialize
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]     self.startup.phase("pull-initialized")
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/connectors/npu/async_cam_runtime/async_cam_startup.py", line 126, in phase
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]     self._wait(self._keys(stage, range(self.world_size)))
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/connectors/npu/async_cam_runtime/async_cam_startup.py", line 115, in _wait
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]     self.check_failure()
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]   File "/workspace/afd-plugin/afd_plugin/connectors/npu/async_cam_runtime/async_cam_startup.py", line 100, in check_failure
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091]     raise RuntimeError(self._store.get(signal).decode())
(Worker_DP1_TP0_EP4 pid=25641) ERROR 12-04 03:35:43 [multiproc_executor.py:1091] RuntimeError: EPLB expert views do not cover every routed layer

