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
问题3：不支持ep
```
[2026-11-25 15:52:57.831354] [DEBUG] [build_dataloader.py:713] [rank:0] 	> Dynamic loader selected: samples=1 token_budget=128 remaining_samples=7 remaining_tokens=679
[2026-11-25 15:52:57.833376] [DEBUG] [get_batch.py:396] [rank:0] 	> Parallel batch flow: source=online, tp_rank=0/2, cp_rank=0/2, source_owner=True, source_shape=(1, 100), local_shape=(1, 50), global_boundaries=3
[rank0]:[W1125 15:52:57.719737060 TensorFactories.cpp:423] Warning: Cannot create tensor with interal format while allow_internel_format=False, tensor will be created with base format. (function operator())
2026-11-25 15:52:59,023 [INFO] hyper_parallel.trainer.runtime.memory_profiler: Memory snapshot dumped to /home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/TL1/hyper-parallel/output/training_demo/memory_snapshot/snapshot_2026-11-25-15-52-58_0.pickle
[rank0]: Traceback (most recent call last):
[rank0]:   File "<frozen runpy>", line 198, in _run_module_as_main
[rank0]:   File "<frozen runpy>", line 88, in _run_code
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/TL1/hyper-parallel/examples/training_demo/train_text.py", line 30, in <module>
[rank0]:     main()
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/TL1/hyper-parallel/examples/training_demo/train_text.py", line 26, in main
[rank0]:     trainer.train()
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/runtime/process_recovery.py", line 72, in _run
[rank0]:     return train(trainer)
[rank0]:            ^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/text_trainer.py", line 381, in train
[rank0]:     epoch_exhausted = self._train_epoch(epoch, balanced_loader)
[rank0]:                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/text_trainer.py", line 341, in _train_epoch
[rank0]:     self.train_step(data_iterator)
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/runtime/process_recovery.py", line 95, in _run_step
[rank0]:     return train_step(trainer, *args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/text_trainer.py", line 296, in train_step
[rank0]:     loss, loss_dict = self.forward_backward_step(
[rank0]:                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/text_trainer.py", line 263, in forward_backward_step
[rank0]:     loss, loss_dict = self.base.forward_backward_step(model_inputs, loss_inputs)
[rank0]:                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/base.py", line 956, in forward_backward_step
[rank0]:     outputs: ModelOutput = self.model(**micro_batch, use_cache=False)
[rank0]:                            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1775, in _wrapped_call_impl
[rank0]:     return self._call_impl(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1881, in _call_impl
[rank0]:     return inner()
[rank0]:            ^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1829, in inner
[rank0]:     result = forward_call(*args, **kwargs)
[rank0]:              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/utils/generic.py", line 911, in wrapper
[rank0]:     output = func(self, *args, **kwargs)
[rank0]:              ^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/models/qwen3_moe/modeling_qwen3_moe.py", line 670, in forward
[rank0]:     outputs: MoeModelOutputWithPast = self.model(
[rank0]:                                       ^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1775, in _wrapped_call_impl
[rank0]:     return self._call_impl(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1786, in _call_impl
[rank0]:     return forward_call(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/utils/generic.py", line 1040, in wrapper
[rank0]:     output = func(self, *args, **kwargs)
[rank0]:              ^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/utils/output_capturing.py", line 252, in wrapper
[rank0]:     outputs = func(self, *args, **kwargs)
[rank0]:               ^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/models/qwen3_moe/modeling_qwen3_moe.py", line 509, in forward
[rank0]:     hidden_states = decoder_layer(
[rank0]:                     ^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/modeling_layers.py", line 93, in __call__
[rank0]:     return super().__call__(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1775, in _wrapped_call_impl
[rank0]:     return self._call_impl(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1881, in _call_impl
[rank0]:     return inner()
[rank0]:            ^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1829, in inner
[rank0]:     result = forward_call(*args, **kwargs)
[rank0]:              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/models/qwen3_moe/modeling_qwen3_moe.py", line 351, in forward
[rank0]:     hidden_states = self.mlp(hidden_states)
[rank0]:                     ^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1775, in _wrapped_call_impl
[rank0]:     return self._call_impl(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1786, in _call_impl
[rank0]:     return forward_call(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/distributed/_builder/forward_rewriter.py", line 677, in local_region_forward
[rank0]:     output = compute_fn(*args, **kwargs)
[rank0]:              ^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/models/qwen3_moe/modeling_qwen3_moe.py", line 285, in forward
[rank0]:     final_hidden_states = self.experts(hidden_states_reshaped, selected_experts, routing_weights)
[rank0]:                           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1775, in _wrapped_call_impl
[rank0]:     return self._call_impl(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1881, in _call_impl
[rank0]:     return inner()
[rank0]:            ^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1829, in inner
[rank0]:     result = forward_call(*args, **kwargs)
[rank0]:              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/components/modules/moe/grouped_experts/grouped_experts.py", line 466, in forward
[rank0]:     hidden, counts, weights, send_splits, recv_splits, recv_inverse = self.dispatch(
[rank0]:                                                                       ^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/components/modules/moe/grouped_experts/ep/ep_grouped_experts.py", line 107, in dispatch
[rank0]:     return self.ep_context.dispatch(hidden_states, expert_ids, routing_weights)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/distributed/expert_parallel/ep_context.py", line 248, in dispatch
[rank0]:     send, receive = self._slot_split_sizes(counts, routing_weights is not None)
[rank0]:                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/distributed/expert_parallel/ep_context.py", line 225, in _slot_split_sizes
[rank0]:     raise ValueError("all EP ranks must agree on whether slot routing_weights are transported")
[rank0]: ValueError: all EP ranks must agree on whether slot routing_weights are transported
[ERROR] 2026-11-25-15:52:59 (PID:1671973, Device:0, RankID:-1) ERR99999 UNKNOWN applicaiton exception

```
问题4：不支持pp
```
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/examples/training_demo/train_text.py", line 30, in <module>
    main()
  File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/examples/training_demo/train_text.py", line 25, in main
    trainer = TextTrainer(config)
              ^^^^^^^^^^^^^^^^^^^
  File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/runtime/process_recovery.py", line 41, in _construct
    initialize(trainer, config)
  File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/text_trainer.py", line 56, in __init__
    self.base._setup()
  File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/base.py", line 348, in _setup
    raise ValueError(
ValueError: training.backend='fake' supports pp_size == 1 only (got accelerator.pp_size=2). Pipeline-parallel questions need a real distributed run.
[ERROR] 2026-11-25-15:55:44 (PID:1673028, Device:-1, RankID:-1) ERR99999 UNKNOWN applicaiton exception

```
问题5：不支持codegen
```
2026-11-25 16:09:03,426 [INFO] hyper_parallel.trainer.runtime.memory_profiler: Memory snapshot dumped to /home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/outputs/qwen3_8/fake_run/memory_snapshot/snapshot_2026-11-25-16-09-03_0.pickle
[rank0]: Traceback (most recent call last):
[rank0]:   File "<frozen runpy>", line 198, in _run_module_as_main
[rank0]:   File "<frozen runpy>", line 88, in _run_code
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/scripts/train_lm.py", line 34, in <module>
[rank0]:     main()
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/scripts/train_lm.py", line 30, in main
[rank0]:     trainer.train()
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/runtime/process_recovery.py", line 72, in _run
[rank0]:     return train(trainer)
[rank0]:            ^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/text_trainer.py", line 381, in train
[rank0]:     epoch_exhausted = self._train_epoch(epoch, balanced_loader)
[rank0]:                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/text_trainer.py", line 341, in _train_epoch
[rank0]:     self.train_step(data_iterator)
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/runtime/process_recovery.py", line 95, in _run_step
[rank0]:     return train_step(trainer, *args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/text_trainer.py", line 296, in train_step
[rank0]:     loss, loss_dict = self.forward_backward_step(
[rank0]:                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/text_trainer.py", line 263, in forward_backward_step
[rank0]:     loss, loss_dict = self.base.forward_backward_step(model_inputs, loss_inputs)
[rank0]:                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/trainer/base.py", line 956, in forward_backward_step
[rank0]:     outputs: ModelOutput = self.model(**micro_batch, use_cache=False)
[rank0]:                            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1775, in _wrapped_call_impl
[rank0]:     return self._call_impl(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1881, in _call_impl
[rank0]:     return inner()
[rank0]:            ^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1829, in inner
[rank0]:     result = forward_call(*args, **kwargs)
[rank0]:              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/models/qwen3_5/adapter/chunk_loss.py", line 113, in forward
[rank0]:     return _chunk_loss_forward(model, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/models/qwen3_5/adapter/chunk_loss.py", line 57, in _chunk_loss_forward
[rank0]:     outputs = model.model(past_key_values=None, use_cache=False, **kwargs)
[rank0]:               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1775, in _wrapped_call_impl
[rank0]:     return self._call_impl(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1786, in _call_impl
[rank0]:     return forward_call(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/utils/generic.py", line 1040, in wrapper
[rank0]:     output = func(self, *args, **kwargs)
[rank0]:              ^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/utils/output_capturing.py", line 252, in wrapper
[rank0]:     outputs = func(self, *args, **kwargs)
[rank0]:               ^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py", line 1212, in forward
[rank0]:     hidden_states = decoder_layer(
[rank0]:                     ^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/modeling_layers.py", line 92, in __call__
[rank0]:     return self._gradient_checkpointing_func(partial(super().__call__, **kwargs), *args)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/_compile.py", line 53, in inner
[rank0]:     return disable_fn(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/_dynamo/eval_frame.py", line 1044, in _fn
[rank0]:     return fn(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/utils/checkpoint.py", line 496, in checkpoint
[rank0]:     return CheckpointFunction.apply(function, preserve, *args)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/autograd/function.py", line 581, in apply
[rank0]:     return super().apply(*args, **kwargs)  # type: ignore[misc]
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/utils/checkpoint.py", line 262, in forward
[rank0]:     outputs = run_function(*args)
[rank0]:               ^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1775, in _wrapped_call_impl
[rank0]:     return self._call_impl(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1881, in _call_impl
[rank0]:     return inner()
[rank0]:            ^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1829, in inner
[rank0]:     result = forward_call(*args, **kwargs)
[rank0]:              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py", line 788, in forward
[rank0]:     hidden_states = self.linear_attn(
[rank0]:                     ^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1775, in _wrapped_call_impl
[rank0]:     return self._call_impl(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/miniconda3/envs/hppta/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1786, in _call_impl
[rank0]:     return forward_call(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/components/modules/attention/gated_delta_net/gated_delta_net.py", line 289, in forward
[rank0]:     return self._forward_training(*args, **kwargs)
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/components/modules/attention/gated_delta_net/gated_delta_net.py", line 309, in _forward_training
[rank0]:     output = self.execute_attention_pipeline(operands, info)
[rank0]:              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/components/modules/attention/gated_delta_net/cp_gated_delta_net.py", line 138, in execute_attention_pipeline
[rank0]:     mixed = self._convolve_local_heads(mixed, info)
[rank0]:             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/components/modules/attention/gated_delta_net/cp_gated_delta_net.py", line 121, in _convolve_local_heads
[rank0]:     return fused_causal_conv1d(mixed, weight, bias, backend=self.conv_backend, dilation=conv.dilation[0])
[rank0]:            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/components/functional/linear_attention_convolution.py", line 268, in fused_causal_conv1d
[rank0]:     output = _triton_convolution(extended, weight, bias, info, offsets, halo is None)
[rank0]:              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]:   File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/components/functional/linear_attention_convolution.py", line 161, in _triton_convolution
[rank0]:     from fla.modules.conv import causal_conv1d  # pylint: disable=import-outside-toplevel
[rank0]:     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rank0]: ModuleNotFoundError: No module named 'fla'
[ERROR] 2026-11-25-16:09:04 (PID:1679679, Device:0, RankID:-1) ERR99999 UNKNOWN applicaiton exception
INFO:hyper_parallel.models._transformers.model_builder:FSDP2Manager: no strategy_config provided; skipping FSDP2 wrap
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!
[transformers] The fast path is not available because one of the required library is not installed. Falling back to torch implementation. To install follow https://github.com/fla-org/flash-linear-attention#installation and https://github.com/Dao-AILab/causal-conv1d
INFO:hyper_parallel.distributed._builder.rule_resolver:plan_overrides: merge into model.layers.23.self_attn (glob '*.self_attn')
INFO:hyper_parallel.distributed._builder.rule_resolver:plan_overrides: merge into model.layers.7.self_attn (glob '*.self_attn')
INFO:hyper_parallel.distributed._builder.rule_resolver:plan_overrides: merge into model.layers.15.self_attn (glob '*.self_attn')
INFO:hyper_parallel.distributed._builder.rule_resolver:plan_overrides: merge into model.layers.27.self_attn (glob '*.self_attn')
INFO:hyper_parallel.distributed._builder.rule_resolver:plan_overrides: merge into model.layers.11.self_attn (glob '*.self_attn')
INFO:hyper_parallel.distributed._builder.rule_resolver:plan_overrides: merge into model.layers.31.self_attn (glob '*.self_attn')
INFO:hyper_parallel.distributed._builder.rule_resolver:plan_overrides: merge into model.layers.19.self_attn (glob '*.self_attn')
INFO:hyper_parallel.distributed._builder.rule_resolver:plan_overrides: merge into model.layers.3.self_attn (glob '*.self_attn')
INFO:hyper_parallel.codegen.manager:codegen: generating artifact /home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/models/qwen3_5/generated
WARNING:hyper_parallel.codegen.cli:codegen: codegen generation failed: codegen: no `self.<attr> = <ctor>(...)` call site found for ['Qwen3_5GatedDeltaNet']; the plan replaced modules of this type, so the replacement cannot be sunk without diverging from the plan
Traceback (most recent call last):
  File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/codegen/cli.py", line 48, in main
    return args.func(args)
           ^^^^^^^^^^^^^^^
  File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/codegen/cli.py", line 69, in cmd_generate
    layout = generate_from_native_build(config, artifact_dir=args.output)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/codegen/build.py", line 52, in generate_from_native_build
    return _build_and_publish(config, artifact_dir)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jenkins/workspace/TDT_deployment/ywx1091684/hpPTA/Levi-TL/TL1/hyper-parallel/hyper_parallel/codegen/build.py", line 81, in _build_and_publish
    raise RuntimeError(
RuntimeError: codegen generation failed: codegen: no `self.<attr> = <ctor>(...)` call site found for ['Qwen3_5GatedDeltaNet']; the plan replaced modules of this type, so the replacement cannot be sunk without diverging from the plan
```
