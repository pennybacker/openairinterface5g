# SPDX-License-Identifier: LicenseRef-CSSL-1.0

add_library(polar_cuda MODULE
            nrPolar_coding_cuda.c
            nrPolar_shm_client.cpp
)

set(LDPC_DAEMON_KERNELS
    ${CMAKE_SOURCE_DIR}/openair1/PHY/CODING/nrLDPC_coding/nrLDPC_coding_cuda/ldpc_deinterleave.cu
    ${CMAKE_SOURCE_DIR}/openair1/PHY/CODING/nrLDPC_coding/nrLDPC_coding_cuda/ldpc_rate_matching.cu
    ${CMAKE_SOURCE_DIR}/openair1/PHY/CODING/nrLDPC_coding/nrLDPC_coding_cuda/nrLDPC_decoder_BG1_cuda.cu
)

add_executable(oai_gpu_daemon
               oai_gpu_daemon.cu
               ${LDPC_DAEMON_KERNELS}
)

if (LDPC_GPU_BACKEND STREQUAL "HIP")
  enable_language(HIP)
  set_source_files_properties(oai_gpu_daemon.cu ${LDPC_DAEMON_KERNELS} PROPERTIES LANGUAGE HIP)
  set_target_properties(oai_gpu_daemon PROPERTIES HIP_ARCHITECTURES "gfx90a;gfx1151")
  target_link_libraries(oai_gpu_daemon PRIVATE hip::device)
else()
  enable_language(CUDA)
  if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set_target_properties(oai_gpu_daemon PROPERTIES CUDA_ARCHITECTURES "80;87;90")
  else()
    set_target_properties(oai_gpu_daemon PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  endif()
  find_package(CUDA REQUIRED)
  target_include_directories(oai_gpu_daemon PRIVATE ${CUDA_INCLUDE_DIRS}
      ${CMAKE_SOURCE_DIR}/openair1/PHY/CODING/nrLDPC_coding/nrLDPC_coding_cuda)
endif()

target_link_libraries(polar_cuda PRIVATE log_headers rt pthread)
target_link_libraries(oai_gpu_daemon PRIVATE rt pthread)
set_target_properties(polar_cuda PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set_target_properties(oai_gpu_daemon PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

add_dependencies(nr-uesoftmodem polar_cuda oai_gpu_daemon)
