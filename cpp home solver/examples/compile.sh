cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/mp_solver
