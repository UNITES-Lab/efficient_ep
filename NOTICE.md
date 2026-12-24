# Third-party materials

- The two DeepGEMM trees are BF16 adaptations for different GPU architectures. Each retains its upstream MIT license in [SM90](kernels/sm90/LICENSE) and [SM100](kernels/sm100/LICENSE).
- The [DeepEP integration](kernels/deepep) contains a patch against an upstream source revision and a layout module. The [upstream MIT license](kernels/deepep/LICENSE) accompanies the integration.
- Model and configuration modules in the physical experiments adapt Hugging Face Transformers, Qwen and OLMoE code for distributed execution. The upstream notices are preserved. See the [Apache License, Version 2.0](licenses/Apache-2.0.txt).
- External checkpoints, datasets, CUTLASS, NCCL, FlashAttention, Occult, Tutel, Megatron-Core and other separately installed dependencies retain their own terms. Obtain them from their respective providers.

See the [repository license](LICENSE) and the component-specific notices above.
