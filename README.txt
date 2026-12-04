(EngineCore pid=90116) INFO 12-04 08:00:56 [shm_broadcast.py:878] No available shared memory broadcast block found in 60 seconds. This typically happens when some processes are hanging or doing some time-consuming work (e.g. compilation, weight/kv cache quantization).
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223] WorkerProc hit an exception.
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223] Traceback (most recent call last):
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/v1/executor/multiproc_executor.py", line 1211, in _execute_worker_rpc
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]     output = func(*args, **kwargs)
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm/vllm/v1/worker/worker_base.py", line 410, in execute_model
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]     return self.worker.execute_model(scheduler_output)
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]   File "/vllm-workspace/vllm-ascend/vllm_ascend/worker/worker.py", line 1000, in execute_model
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]     output = self.model_runner.execute_model(scheduler_output, intermediate_tensors)
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]     return func(*args, **kwargs)
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/attention_model_runner_v2.py", line 506, in execute_model
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]     self.connector.attention_step()
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/contextlib.py", line 137, in __enter__
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]     return next(self.gen)
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/connectors/npu/async_cam.py", line 457, in _eplb_attention_step
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]     with self.eplb.step(), self._session.attention_step():
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]          ^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]   File "/usr/local/python3.12.13/lib/python3.12/contextlib.py", line 137, in __enter__
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]     return next(self.gen)
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]            ^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/eplb/npu/runtime.py", line 181, in step
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]     self.note_step()
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/eplb/npu/runtime.py", line 177, in note_step
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]     self._rebalance(epoch)
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/eplb/npu/runtime.py", line 207, in _rebalance
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]     self.control.wait_parked(epoch, attn_ranks)
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/eplb/control.py", line 102, in wait_parked
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]     self._wait(
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]   File "/workspace/afd-plugin/afd_plugin/eplb/control.py", line 71, in _wait
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223]     raise TimeoutError(
(Worker_TP0_EP0 pid=90160) ERROR 12-04 08:01:55 [multiproc_executor.py:1223] TimeoutError: EPLB Attention ranks to park for epoch 1 timed out after 120s; the peer role may have stopped






INFO:     Started server process [93502]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
2026-12-04 08:01:55,108 - ERROR - AFD NPU FFN worker loop failed
Traceback (most recent call last):
  File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/ffn_worker.py", line 170, in ffn_worker_loop
    self._run_ffn_server_loop()
  File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/ffn_worker.py", line 225, in _run_ffn_server_loop
    while self.model_runner.execute_connector_driven_step(event.is_set()):
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/async_ffn_model_runner.py", line 444, in execute_connector_driven_step
    self._eplb_note_step()
  File "/workspace/afd-plugin/afd_plugin/v1/worker/npu/async_ffn_model_runner.py", line 417, in _eplb_note_step
    eplb.note_step()
  File "/workspace/afd-plugin/afd_plugin/eplb/npu/runtime.py", line 312, in note_step
    self._apply(epoch)
  File "/workspace/afd-plugin/afd_plugin/eplb/npu/runtime.py", line 315, in _apply
    plan = EplbPlacement.decode(self.control.wait_plan(epoch))
                                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/afd-plugin/afd_plugin/eplb/control.py", line 97, in wait_plan
    self._wait([key], f"plan for epoch {epoch}")
  File "/workspace/afd-plugin/afd_plugin/eplb/control.py", line 71, in _wait
    raise TimeoutError(
TimeoutError: EPLB plan for epoch 1 timed out after 120s; the peer role may have stopped


