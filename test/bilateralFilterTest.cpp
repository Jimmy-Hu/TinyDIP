/* Developed by Jimmy Hu */

#include <cstdlib>
#include <execution>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>
#include "../base_types.h"
#include "../basic_functions.h"
#include "../image.h"
#include "../image_io.h"
#include "../image_operations.h"
#include "../timer.h"
#include "dictionary_test_common.h"

int main(int argc, char* argv[])
{
    TinyDIP::Timer timer1;
    omp_set_num_threads(18);
    std::cout << "argc parameter: " << std::to_string(argc) << '\n';
    const auto gaussian_3 = [](const auto& input) { return TinyDIP::normalDistribution1D(input, 3.0); };

    if (argc == 3)
    {
        const std::string input_path = std::string(argv[1]);
        const auto input_img = TinyDIP::bmp_read(input_path.c_str(), true);
        const std::vector<std::size_t> window_sizes(input_img.getDimensionality(), 20);
        const auto output_img = TinyDIP::bilateral_filter(
            std::execution::seq,
            input_img,
            window_sizes,
            gaussian_3,
            gaussian_3);
        const std::string output_path = std::string(argv[2]);
        std::cout << "Save output to " << output_path << '\n';
        TinyDIP::bmp_write(output_path.c_str(), output_img);
    }
    else
    {
        const std::string input_path = resolve_file_upwards("InputImages/RainImages/S__55246868.bmp", 2);
        const auto input_img = TinyDIP::bmp_read(input_path.c_str(), true);
        std::cout << "Input image size: " << input_img.getWidth() << "x" << input_img.getHeight() << '\n';
        const auto double_image = TinyDIP::to_double(input_img);

        const auto progress_reporter = [](const double progress)
        {
            std::cout << "\rProcessing: "
                      << std::fixed << std::setprecision(1)
                      << (progress * 100.0) << "%" << std::flush << '\n';
        };
        const std::vector<std::size_t> window_sizes(input_img.getDimensionality(), 20);
        const auto bilateral_filter_output = TinyDIP::bilateral_filter(
            std::execution::par,
            double_image,
            window_sizes,
            gaussian_3,
            gaussian_3,
            TinyDIP::mirror,
            progress_reporter);
        const auto difference_output = TinyDIP::increase_intensity(
            TinyDIP::difference(double_image, bilateral_filter_output),
            static_cast<TinyDIP::GrayScale>(50));
        const std::string difference_output_path = "difference_output";
        std::cout << "Save output to " << difference_output_path << '\n';
        TinyDIP::bmp_write(difference_output_path.c_str(), difference_output);
    }
    return EXIT_SUCCESS;
}
