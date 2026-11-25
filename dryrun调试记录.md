问题1：
首次报错word_size未获取到：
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

问题2：No backend type associated with device type npu

```
2026-11-25 14:14:22,823 [INFO] hyper_parallel.models._transformers.model_builder: Running ShardingPlanner.plan(tp=2, cp=2, ep=2, sequence_parallel=True, loss_parallel=True)
2026-11-25 14:14:22,836 [INFO] hyper_parallel.distributed._builder.planner: virtual EP: mapped explicitly EP-sharded parameters to the derived expert mesh: [('model.layers.0.mlp.experts', ['gate_up_proj', 'down_proj']), ('model.layers.1.mlp.experts', ['gate_up_proj', 'down_proj']), ('model.layers.2.mlp.experts', ['gate_up_proj', 'down_proj']), ('model.layers.3.mlp.experts', ['gate_up_proj', 'down_proj'])]
2026-11-25 14:14:22,847 [INFO] hyper_parallel.distributed._builder.parameter_sharding: virtual-EP mesh: using {'edp_replicate': 2, 'edp_shard': 2, 'ep': 2} for parameter sharding, explicit compute injection, and FSDP source metadata
2026-11-25 14:14:22,847 [INFO] torch_npu.env: get env RANK = 0
/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch_npu/utils/storage.py:55: UserWarning: TypedStorage is deprecated. It will be removed in the future and UntypedStorage will be the only storage class. This should only matter to you if you are using storages directly.  To access UntypedStorage directly, use tensor.untyped_storage() instead of tensor.storage()
  if self.device.type != 'cpu':
2026-11-25 14:14:22,878 [INFO] hyper_parallel.distributed.tensor_parallel.head_count: head-count adjustment: model.layers.0.self_attn.num_heads 32 -> 16 (tp_size=2)
2026-11-25 14:14:22,878 [INFO] hyper_parallel.distributed.tensor_parallel.head_count: head-count adjustment: model.layers.0.self_attn.num_key_value_heads 4 -> 2 (tp_size=2)
2026-11-25 14:14:22,886 [INFO] hyper_parallel.distributed.tensor_parallel.head_count: head-count adjustment: model.layers.1.self_attn.num_heads 32 -> 16 (tp_size=2)
2026-11-25 14:14:22,886 [INFO] hyper_parallel.distributed.tensor_parallel.head_count: head-count adjustment: model.layers.1.self_attn.num_key_value_heads 4 -> 2 (tp_size=2)
2026-11-25 14:14:22,893 [INFO] hyper_parallel.distributed.tensor_parallel.head_count: head-count adjustment: model.layers.2.self_attn.num_heads 32 -> 16 (tp_size=2)
2026-11-25 14:14:22,893 [INFO] hyper_parallel.distributed.tensor_parallel.head_count: head-count adjustment: model.layers.2.self_attn.num_key_value_heads 4 -> 2 (tp_size=2)
2026-11-25 14:14:22,899 [INFO] hyper_parallel.distributed.tensor_parallel.head_count: head-count adjustment: model.layers.3.self_attn.num_heads 32 -> 16 (tp_size=2)
2026-11-25 14:14:22,899 [INFO] hyper_parallel.distributed.tensor_parallel.head_count: head-count adjustment: model.layers.3.self_attn.num_key_value_heads 4 -> 2 (tp_size=2)
2026-11-25 14:14:22,904 [INFO] hyper_parallel.distributed._builder.applier: boundary model.layers.2.mlp: injection[the module's own forward (no fn injected, region_dispatch=False declared)], region_dispatch=False → black-box hosting (local execution inside the region, propagation checks skipped, declarative rewrap)
2026-11-25 14:14:22,905 [INFO] hyper_parallel.distributed._builder.applier: boundary model.layers.3.mlp: injection[the module's own forward (no fn injected, region_dispatch=False declared)], region_dispatch=False → black-box hosting (local execution inside the region, propagation checks skipped, declarative rewrap)
2026-11-25 14:14:22,905 [INFO] hyper_parallel.distributed._builder.applier: boundary model.layers.0.mlp: injection[the module's own forward (no fn injected, region_dispatch=False declared)], region_dispatch=False → black-box hosting (local execution inside the region, propagation checks skipped, declarative rewrap)
2026-11-25 14:14:22,905 [INFO] hyper_parallel.distributed._builder.applier: boundary model.layers.1.mlp: injection[the module's own forward (no fn injected, region_dispatch=False declared)], region_dispatch=False → black-box hosting (local execution inside the region, propagation checks skipped, declarative rewrap)
2026-11-25 14:14:22,909 [INFO] hyper_parallel.models._transformers.model_builder: Sharding plan applied; source_shard_info keys=39
[rank0]:[W1125 14:14:23.724101680 NPUCachingAllocator.cpp:202] Warning: The current CANN and Soc versions require processing for 32 padding size, with memory allocation. (function operator())
2026-11-25 14:14:23,016 [INFO] hyper_parallel.distributed._builder.fsdp_adapter: Applied source-layout SUM gradient scaling: dp_size=2, cp_size=2, tp_size=2, source_gradient_domain_size=4, factor=0.25, units=9
2026-11-25 14:14:23,016 [INFO] hyper_parallel.distributed._builder.fsdp_adapter: Applied FSDP2 to 8 child units and the root module
2026-11-25 14:14:23,017 [INFO] hyper_parallel.distributed._builder.fsdp_adapter: FSDP2 wrap applied
[rank0]: Traceback (most recent call last):
[rank0]:   File "<frozen runpy>", line 198, in _run_module_as_main
[rank0]:   File "<frozen runpy>", line 88, in _run_code
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/examples/training_demo/train_text.py", line 30, in <module>
[rank0]:     main()
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/examples/training_demo/train_text.py", line 25, in main
[rank0]:     trainer = TextTrainer(config)
[rank0]:               ^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/trainer/runtime/process_recovery.py", line 41, in _construct
[rank0]:     initialize(trainer, config)
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/trainer/text_trainer.py", line 63, in __init__
[rank0]:     self.base._build_model()
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/trainer/base.py", line 404, in _build_model
[rank0]:     self.model = self.config.model.build(
[rank0]:                  ^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/trainer/config/target.py", line 110, in build
[rank0]:     return self._target_(**kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/examples/training_demo/qwen3_moe/cropped_qwen3_moe.py", line 146, in build_cropped_qwen3_moe
[rank0]:     return HyperAutoModelForCausalLM.from_config(
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/models/_transformers/auto_model.py", line 380, in from_config
[rank0]:     return cls._build_model(
[rank0]:            ^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/models/_transformers/auto_model.py", line 481, in _build_model
[rank0]:     model = apply_model_infrastructure(
[rank0]:             ^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/models/_transformers/model_builder.py", line 803, in apply_model_infrastructure
[rank0]:     model = _materialize_and_load_model(
[rank0]:             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/models/_transformers/model_builder.py", line 561, in _materialize_and_load_model
[rank0]:     _initialize_model_weights(model)
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/models/_transformers/model_builder.py", line 362, in _initialize_model_weights
[rank0]:     initialize_weights()
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 120, in decorate_context
[rank0]:     return func(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/contextlib.py", line 81, in inner
[rank0]:     return func(*args, **kwds)
[rank0]:            ^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/modeling_utils.py", line 2569, in initialize_weights
[rank0]:     smart_apply_fn(self._initialize_weights, self.is_custom_code())
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/modeling_utils.py", line 2558, in smart_apply
[rank0]:     smart_apply(child, child._initialize_weights, is_custom_code)
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/modeling_utils.py", line 2560, in smart_apply
[rank0]:     smart_apply(child, fn, is_custom_code)
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/modeling_utils.py", line 2561, in smart_apply
[rank0]:     fn(module, is_custom_code)
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/modeling_utils.py", line 2538, in _initialize_weights
[rank0]:     self._init_weights(module)
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 120, in decorate_context
[rank0]:     return func(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/models/qwen3_moe/modeling_qwen3_moe.py", line 377, in _init_weights
[rank0]:     super()._init_weights(module)
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 120, in decorate_context
[rank0]:     return func(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/modeling_utils.py", line 2481, in _init_weights
[rank0]:     init.normal_(module.weight, mean=0.0, std=std)
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/initialization.py", line 54, in normal_
[rank0]:     return TORCH_INIT_FUNCTIONS["normal_"](tensor, mean=mean, std=std, generator=generator)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/init.py", line 261, in normal_
[rank0]:     return torch.overrides.handle_torch_function(
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/overrides.py", line 1750, in handle_torch_function
[rank0]:     result = torch_func_method(public_api, types, args, kwargs)
[rank0]:              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/core/dtensor/dtensor_base.py", line 90, in __torch_function__
[rank0]:     out = _OP_DISPATCHER.dispatch(func, args, kwargs)
[rank0]:           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/core/shard/_op_dispatch.py", line 863, in dispatch
[rank0]:     result = self._dispatch_random_op(op_name, op_call, args, kwargs)
[rank0]:              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/core/shard/_op_dispatch.py", line 368, in _dispatch_random_op
[rank0]:     self._rng_tracker = OffsetBasedRNGTracker()
[rank0]:                         ^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/hyper-parallel/hyper_parallel/core/dtensor/random.py", line 178, in __init__
[rank0]:     dist.broadcast(rng_state, 0)
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/distributed/c10d_logger.py", line 81, in wrapper
[rank0]:     return func(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py", line 2835, in broadcast
[rank0]:     work = group.broadcast([tensor], opts)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]: RuntimeError: No backend type associated with device type npu
[ERROR] 2026-11-25-14:14:24 (PID:1656327, Device:0, RankID:-1) ERR99999 UNKNOWN applicaiton exception
```