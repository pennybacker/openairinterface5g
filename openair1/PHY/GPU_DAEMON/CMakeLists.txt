# SPDX-License-Identifier: LicenseRef-CSSL-1.0

set(LDPC_DAEMON_KERNELS
    ${CMAKE_SOURCE_DIR}/openair1/PHY/CODING/nrLDPC_coding/nrLDPC_coding_cuda/ldpc_deinterleave.cu
    ${CMAKE_SOURCE_DIR}/openair1/PHY/CODING/nrLDPC_coding/nrLDPC_coding_cuda/ldpc_rate_matching.cu
    ${CMAKE_SOURCE_DIR}/openair1/PHY/CODING/nrLDPC_coding/nrLDPC_coding_cuda/nrLDPC_decoder_BG1_cuda.cu
)

set(GPU_DAEMON_SRCS
    pdcch_polar_worker.cu
    pdsch_ldpc_worker.cu
    fd_chanmod_worker.cu
)

add_executable(oai_gpu_daemon
               ${GPU_DAEMON_SRCS}
               ${LDPC_DAEMON_KERNELS}
)

if (LDPC_GPU_BACKEND STREQUAL "HIP")
  enable_language(HIP)
  set_source_files_properties(${GPU_DAEMON_SRCS} ${LDPC_DAEMON_KERNELS} PROPERTIES LANGUAGE HIP)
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
  target_include_directories(oai_gpu_daemon PRIVATE
      ${CUDA_INCLUDE_DIRS}
      ${CMAKE_SOURCE_DIR}/openair1/PHY/CODING/nrLDPC_coding/nrLDPC_coding_cuda
      ${CMAKE_SOURCE_DIR}/openair1/PHY/CODING/nrPolar_tools/nrPolar_cuda)
endif()

target_link_libraries(oai_gpu_daemon PRIVATE rt pthread)
set_target_properties(oai_gpu_daemon PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_dependencies(nr-uesoftmodem oai_gpu_daemon)
