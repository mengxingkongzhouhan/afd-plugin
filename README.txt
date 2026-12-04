(EngineCore_DP0 pid=4344) INFO 12-04 02:26:13 [compilation.py:393] Enabled custom fusions: norm_quant, act_quant
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223] WorkerProc hit an exception.
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223] Traceback (most recent call last):
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/ffn_worker.py", line 162, in start_ffn_server_loop
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]     self.model_runner.initialize_afd_connector()
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/async_ffn_model_runner.py", line 200, in initialize_afd_connector
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]     self.connector.init_afd_connector()
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/connectors/npu/async_cam.py", line 347, in init_afd_connector
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]     self.cam_pg = init_afd_process_group(
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]                   ^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/distributed/afd_process_group.py", line 90, in init_afd_process_group
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]     store_callback(prefixed_store)
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/connectors/npu/async_cam.py", line 385, in _initialize_graph_startup
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]     self.graph_startup.initialize(store, signature)
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/connectors/npu/async_cam_runtime/async_cam_startup.py", line 75, in initialize
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]     self._negotiate(
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/connectors/npu/async_cam_runtime/async_cam_startup.py", line 153, in _negotiate
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]     self.mode = resolve_ffn_mode(plans)
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]                 ^^^^^^^^^^^^^^^^^^^^^^^
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/connectors/npu/async_cam_runtime/async_cam_startup.py", line 33, in resolve_ffn_mode
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223]     raise ValueError(
(Worker_DP0_EP0 pid=4712) ERROR 12-04 02:26:13 [multiproc_executor.py:1223] ValueError: Async FFN layered executor is unsupported: layered GMM layer 43: missing loaded w13_weight
