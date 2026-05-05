# bconv

Sources for the BConv foundational HE operator.

- Kernel: `op_kernel/b_conv.cpp`, `op_kernel/b_conv_v1.cpp`
- Host: `op_host/b_conv.cpp`, `op_host/b_conv_v1.cpp`
- Tiling: `op_host/b_conv_tiling.h`, `op_host/b_conv_v1_tiling.h`
- TensorFlow plugin: `framework/tf_plugin/tensorflow_b_conv_plugin.cc`
- Included in default full profile: yes
