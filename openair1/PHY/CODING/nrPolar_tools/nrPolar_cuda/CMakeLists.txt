# SPDX-License-Identifier: LicenseRef-CSSL-1.0

add_library(polar_cuda MODULE
            nrPolar_coding_cuda.c
            nrPolar_shm_client.cpp
)

target_link_libraries(polar_cuda PRIVATE log_headers rt pthread)
set_target_properties(polar_cuda PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_dependencies(nr-uesoftmodem polar_cuda)
