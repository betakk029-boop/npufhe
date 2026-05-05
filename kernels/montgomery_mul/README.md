# montgomery_mul

Sources for the MontgomeryMul foundational HE operator.

- Kernel: `op_kernel/montgomery_mul.cpp`, `op_kernel/montgomery_mul_v1.cpp`
- Host: `op_host/montgomery_mul.cpp`, `op_host/montgomery_mul_v1.cpp`
- Tiling: `op_host/montgomery_mul_tiling.h`, `op_host/montgomery_mul_v1_tiling.h`
- TensorFlow plugin: `framework/tf_plugin/tensorflow_montgomery_mul_plugin.cc`
- Included in default full profile: yes
