he_register_operator(
    NAME add_mod
    HOST_SRCS
        ${CMAKE_CURRENT_LIST_DIR}/op_host/add_mod.cpp
    OPBUILD_SRCS
        ${CMAKE_CURRENT_LIST_DIR}/op_host/add_mod.cpp
    KERNEL_SRCS
        ${CMAKE_CURRENT_LIST_DIR}/op_kernel/add_mod.cpp
    KERNEL_FILES
        add_mod=${CMAKE_CURRENT_LIST_DIR}/op_kernel/add_mod.cpp
    KERNEL_INCLUDE_DIRS
        ${CMAKE_CURRENT_LIST_DIR}/op_kernel
    TF_PLUGIN_SRCS
        ${CMAKE_CURRENT_LIST_DIR}/framework/tf_plugin/tensorflow_add_mod_plugin.cc
    FRAMEWORK_DIR
        ${CMAKE_SOURCE_DIR}/framework/tf_plugin
)
