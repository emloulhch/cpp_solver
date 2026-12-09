cmake_minimum_required(VERSION 3.20)

project(
    mp_solver
    VERSION 0.1.0
    LANGUAGES CXX
)

find_package(casadi CONFIG REQUIRED)

if(TARGET casadi::casadi)
    set(CASADI_TARGET casadi::casadi)
elseif(TARGET casadi)
    set(CASADI_TARGET casadi)
else()
    message(FATAL_ERROR "Cible CMake CasADi introuvable")
endif()

add_library(mp_solver STATIC
    src/solver.cpp
)

target_compile_features(mp_solver PUBLIC cxx_std_20)

set_target_properties(mp_solver PROPERTIES
    CXX_EXTENSIONS OFF
)

target_include_directories(mp_solver PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(mp_solver PUBLIC
    ${CASADI_TARGET}
)

if(MSVC)
    target_compile_options(mp_solver PRIVATE /W4)
else()
    target_compile_options(mp_solver PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_executable(mp_demo
    examples/main.cpp
)

target_link_libraries(mp_demo PRIVATE mp_solver)

include(CTest)

if(BUILD_TESTING)
    add_executable(mp_tests
        tests/tests.cpp
    )

    target_link_libraries(mp_tests PRIVATE mp_solver)

    add_test(
        NAME mp_tests
        COMMAND mp_tests
    )

    set_tests_properties(mp_tests PROPERTIES
        TIMEOUT 120
    )
endif()
