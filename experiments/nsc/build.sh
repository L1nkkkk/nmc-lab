#!/bin/bash
set -eu
mkdir -p bin raw streams models plots
g++ -O3 -fPIC -shared -std=c++17 vendor/meshoptimizer/src/*.cpp -o bin/libmeshoptimizer.so
g++ -O3 -fPIC -shared -std=c++17 src/raster.cpp -o bin/raster.so
