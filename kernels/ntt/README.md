# ntt

Sources for the core `NTT` operator migrated from `ops/NTT5Stage` `bat_ntt5_stage_tile_v3`.

- Kernel: `op_kernel/ntt.cpp`
- Host: `op_host/ntt.cpp`
- Tiling: `op_host/ntt_tiling.h`, `op_kernel/ntt_tiling.h`
- Shared helpers: staged SOA tiling headers plus `op_kernel/bat_ntt_middle_montgomery_mul_helper.h`
- TensorFlow plugin: `framework/tf_plugin/tensorflow_ntt_plugin.cc`
- Included in default full profile: no
