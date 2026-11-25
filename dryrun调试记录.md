首次报错：
```
2026-11-25 11:30:43,311 [INFO] torch_npu.env: get env LOCAL_RANK = 0
2026-11-25 11:30:44,224 [INFO] torch_npu.env: get env HP_FAKE_WORLD_SIZE = 8
2026-11-25 11:30:44,225 [INFO] hyper_parallel.trainer.runtime.distributed: Using single-process fake backend: compute is real, collectives are local no-ops; logical world size = 8.
2026-11-25 11:30:44,226 [INFO] hyper_parallel.trainer.base: Process rank: -1, world size: -1
[rank-1]: Traceback (most recent call last):
[rank-1]:   File "<frozen runpy>", line 198, in _run_module_as_main
[rank-1]:   File "<frozen runpy>", line 88, in _run_code
[rank-1]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/examples/training_demo/train_text.py", line 30, in <module>
[rank-1]:     main()
[rank-1]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/examples/training_demo/train_text.py", line 25, in main
[rank-1]:     trainer = TextTrainer(config)
[rank-1]:               ^^^^^^^^^^^^^^^^^^^
[rank-1]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/trainer/runtime/process_recovery.py", line 41, in _construct
[rank-1]:     initialize(trainer, config)
[rank-1]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/trainer/text_trainer.py", line 56, in __init__
[rank-1]:     self.base._setup()
[rank-1]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/trainer/base.py", line 380, in _setup
[rank-1]:     self.distributed_setup = create_distributed_setup_from_config(self.config)
[rank-1]:                              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank-1]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/trainer/runtime/distributed.py", line 199, in create_distributed_setup_from_config
[rank-1]:     layout = resolve_parallel_layout(topology_spec, world_size)
[rank-1]:              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank-1]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/distributed/mesh.py", line 107, in resolve_parallel_layout
[rank-1]:     world_size = _positive_world_size(world_size)
[rank-1]:                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank-1]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/distributed/mesh.py", line 54, in _positive_world_size
[rank-1]:     raise ValueError(f"world_size must be a positive integer, got {value!r}")
[rank-1]: ValueError: world_size must be a positive integer, got -1
[ERROR] 2026-11-25-11:30:46 (PID:1655716, Device:0, RankID:-1) ERR99999 UNKNOWN applicaiton exception

```