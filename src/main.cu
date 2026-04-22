#include "convert.hpp"
#include <tiffio.h>
#include <filesystem>
#include <iostream>
#include <vector>
#include <string>
#include <cassert>
#include <algorithm>
#include <cctype>
#include <cstring>

namespace fs = std::filesystem;

std::vector<std::string> getTiffPaths(const std::string& folder) {
    std::vector<std::string> paths;
    for (const auto& entry : fs::directory_iterator(folder)) {
        if (entry.is_regular_file()) {
            std::string ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext == ".tif" || ext == ".tiff") {
                paths.push_back(entry.path().string());
            }
        }
    }
    return paths;
}

void runConvPipeline(const std::string& input, const std::string& output, int threads) {
    TIFF* tif_in = TIFFOpen(input.c_str(), "r");
    if (!tif_in) {
        std::cerr << "Open failed: " << input << "\n";
        return;
    }

    uint32_t w = 0, h = 0;
    TIFFGetField(tif_in, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(tif_in, TIFFTAG_IMAGELENGTH, &h);
    
    int len = w * h;

    uint32_t* h_in = static_cast<uint32_t*>(_TIFFmalloc(len * sizeof(uint32_t)));
    uint8_t* h_out = static_cast<uint8_t*>(std::malloc(len * sizeof(uint8_t)));
    assert(h_in != nullptr && h_out != nullptr);

    if (!TIFFReadRGBAImageOriented(tif_in, w, h, h_in, ORIENTATION_TOPLEFT, 0)) {
        TIFFClose(tif_in);
        return;
    }
    TIFFClose(tif_in);

    uint32_t* d_in = nullptr;
    uint8_t* d_out = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d_in), len * sizeof(uint32_t));
    cudaMalloc(reinterpret_cast<void**>(&d_out), len * sizeof(uint8_t));

    cudaMemcpy(d_in, h_in, len * sizeof(uint32_t), cudaMemcpyHostToDevice);

    int grid = (len + threads - 1) / threads;
    applyGrayscale<<<grid, threads>>>(d_in, d_out, len);
    cudaDeviceSynchronize();

    cudaMemcpy(h_out, d_out, len * sizeof(uint8_t), cudaMemcpyDeviceToHost);

    TIFF* tif_out = TIFFOpen(output.c_str(), "w");
    if (tif_out) {
        TIFFSetField(tif_out, TIFFTAG_IMAGEWIDTH, w);
        TIFFSetField(tif_out, TIFFTAG_IMAGELENGTH, h);
        TIFFSetField(tif_out, TIFFTAG_SAMPLESPERPIXEL, 1);
        TIFFSetField(tif_out, TIFFTAG_BITSPERSAMPLE, 8);
        TIFFSetField(tif_out, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
        TIFFSetField(tif_out, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
        TIFFSetField(tif_out, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);

        tsize_t span = w * sizeof(uint8_t);
        uint8_t* line = static_cast<uint8_t*>(_TIFFmalloc(span));
        
        for (uint32_t i = 0; i < h; ++i) {
            std::memcpy(line, h_out + (i * w), span);
            TIFFWriteScanline(tif_out, line, i, 0);
        }
        
        _TIFFfree(line);
        TIFFClose(tif_out);
    }

    _TIFFfree(h_in);
    std::free(h_out);
    cudaFree(d_in);
    cudaFree(d_out);

    std::cout << "Processed: " << output << "\n";
}

__global__ void applyGrayscale(const uint32_t* src, uint8_t* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t p = src[i];
        float r = static_cast<float>(p & 0xFF);
        float g = static_cast<float>((p >> 8) & 0xFF);
        float b = static_cast<float>((p >> 16) & 0xFF);
        dst[i] = static_cast<uint8_t>(fminf(0.3f * r + 0.59f * g + 0.11f * b, 255.0f));
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        return 1;
    }

    std::string in_dir = argv[1];
    std::string out_dir = argv[2];
    int t_count = 256;
    
    for (int i = 3; i + 1 < argc; i += 2) {
        if (std::string(argv[i]) == "-t") {
            t_count = std::stoi(argv[i + 1]);
        }
    }

    fs::create_directories(out_dir);
    auto files = getTiffPaths(in_dir);
    
    for (const auto& f : files) {
        std::string base = fs::path(f).stem().string();
        std::string out_path = out_dir + "/" + base + "_gray.tiff";
        runConvPipeline(f, out_path, t_count);
    }
    
    return 0;
}
