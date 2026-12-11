//  Developed by Jimmy Hu

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>
#include "../base_types.h"
#include "../basic_functions.h"
#include "../image.h"
#include "../image_io.h"
#include "../image_operations.h"
#include "../timer.h"
#include "dct3_test_common.h"

template <typename T>
void dct3LargeImageTest(const std::size_t N = 100)
{
    std::vector<TinyDIP::Image<T>> test_input(N, TinyDIP::Image<T>(N, N));
    for (std::size_t z = 1; z <= N; ++z)
    {
        test_input[z - 1].setAllValue((z % 2 == 0) ? static_cast<T>(255) : static_cast<T>(0));
    }

    const std::string dir = "./DCT3/" + std::to_string(N) + "/";
    if (!std::filesystem::is_directory(dir))
    {
        std::filesystem::create_directories(dir);
    }

    for (std::size_t i = 0; i < N; ++i)
    {
        const std::filesystem::path filename = dir + std::to_string(i) + ".dbmp";
        if (!std::filesystem::exists(filename))
        {
            std::cout << "Calculate " << N << "x" << N << "x" << N << " DCT, plane " << i << '\n';
            const auto test_output = TinyDIP::dct3_one_plane(test_input, i);
            const std::filesystem::path path_without_extension = filename.parent_path() / filename.stem();
            TinyDIP::double_image::write(path_without_extension.string().c_str(), test_output);
        }
    }
}

int main(int argc, char* argv[])
{
    TinyDIP::Timer timer1;
    if (argc < 2)
    {
        std::cerr << "Usage: " << argv[0] << " <N>\n";
        return EXIT_FAILURE;
    }
    const std::size_t N = std::stoull(argv[1]);
    dct3LargeImageTest<double>(N);
    return EXIT_SUCCESS;
}
