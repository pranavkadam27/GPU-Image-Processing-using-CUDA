#ifndef CONVERT_HPP
#define CONVERT_HPP

#include <string>
#include <vector>
#include <cstdint>

std::vector<std::string> getTiffPaths(const std::string& folder);

void runConvPipeline(const std::string& input, const std::string& output, int threads = 256);

__global__ void applyGrayscale(const uint32_t* src, uint8_t* dst, int n);

#endif
