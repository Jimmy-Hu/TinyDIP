/* Developed by Jimmy Hu */

#ifndef TINYDIP_DCT3_TEST_COMMON_H
#define TINYDIP_DCT3_TEST_COMMON_H

#include <cstddef>
#include <iostream>
#include <vector>
#include "../base_types.h"
#include "../image.h"
#include "../image_operations.h"
#include "test_assert.h"

template <typename ElementT>
void print3(const std::vector<TinyDIP::Image<ElementT>>& input)
{
    for (const auto& slice : input)
    {
        slice.print();
        std::cout << "*******************\n";
    }
}

template <typename T>
[[nodiscard]] constexpr TinyDIP::Image<T> make_dct2_test_image(
    const std::size_t N1 = 10,
    const std::size_t N2 = 10)
{
    TinyDIP::Image<T> test_input(N1, N2);
    for (std::size_t y = 1; y <= N2; ++y)
    {
        for (std::size_t x = 1; x <= N1; ++x)
        {
            test_input.at(y - 1, x - 1) = static_cast<T>(x * 10 + y);
        }
    }
    return test_input;
}

template <typename T = TinyDIP::GrayScale>
[[nodiscard]] inline TinyDIP::Image<T> make_bicubic_test_image(
    const std::size_t sizex = 3,
    const std::size_t sizey = 3,
    const std::size_t new_sizex = 12,
    const std::size_t new_sizey = 12)
{
    TinyDIP::Image<T> image1(sizex, sizey);
    image1.setAllValue(static_cast<T>(10));
    image1.at(std::size_t{ 2 }, std::size_t{ 2 }) = static_cast<T>(1);
    std::cout << "Width: " << image1.getWidth() << '\n'
              << "Height: " << image1.getHeight() << '\n';
    auto image2 = TinyDIP::copyResizeBicubic(image1, new_sizex, new_sizey);
    std::cout << "Width: " << image2.getWidth() << '\n'
              << "Height: " << image2.getHeight() << '\n';
    image2.print();
    return image2;
}

template <typename T>
[[nodiscard]] constexpr std::vector<TinyDIP::Image<T>> make_dct3_test_volume(
    const std::size_t N1 = 10,
    const std::size_t N2 = 10,
    const std::size_t N3 = 10)
{
    std::vector<TinyDIP::Image<T>> test_input(N3, TinyDIP::Image<T>(N1, N2));
    for (std::size_t z = 1; z <= N3; ++z)
    {
        for (std::size_t y = 1; y <= N2; ++y)
        {
            for (std::size_t x = 1; x <= N1; ++x)
            {
                test_input[z - 1].at(y - 1, x - 1) = static_cast<T>(x * 100 + y * 10 + z);
            }
        }
    }
    return test_input;
}

#endif // TINYDIP_DCT3_TEST_COMMON_H
