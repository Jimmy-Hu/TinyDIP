/* Developed by Jimmy Hu */
#include <cassert>
#include <chrono>
#include "../base_types.h"
#include "../basic_functions.h"
#include "../histogram.h"
#include "../image.h"
#include "../image_operations.h"
#include "../timer.h"

template<typename T>
void absTest(T initVal)
{
    std::size_t sizeNum = 10;
    auto test_img = TinyDIP::Image<T>(sizeNum, sizeNum);
    test_img.setAllValue(initVal);
    TinyDIP::abs(test_img).print();
    return;
}

template<typename T = TinyDIP::RGB_DOUBLE>
void absRGB_DOUBLETest(T initVal)
{
    std::size_t sizeNum = 10;
    auto test_img = TinyDIP::Image<T>(sizeNum, sizeNum);
    test_img.setAllValue(initVal);
    TinyDIP::abs(test_img).print();
    TinyDIP::abs(std::execution::seq, test_img).print();
}

void absHistogramTest()
{
    // Dense Histogram<uint8_t, int> with negative signed counts
    TinyDIP::Histogram<std::uint8_t, int> dense_hist;
    dense_hist[10] = -25;
    dense_hist[200] = 40;
    auto dense_abs = TinyDIP::abs(dense_hist);
    auto dense_abs_par = TinyDIP::abs(std::execution::par, dense_hist);
    assert(dense_abs.getCount(10) == 25);
    assert(dense_abs.getCount(200) == 40);
    assert(dense_abs.getCountSum() == 65);
    assert(dense_abs_par.getCount(10) == 25);
    assert(dense_abs_par.getCountSum() == 65);

    // Sparse Histogram<int, int> and Histogram<RGB_DOUBLE, double> with negative signed counts
    TinyDIP::Histogram<int, int> sparse_hist;
    sparse_hist[-5] = -12;
    sparse_hist[7] = -8;
    sparse_hist[12] = 5;
    auto sparse_abs = TinyDIP::abs(sparse_hist);
    auto sparse_abs_par = TinyDIP::abs(std::execution::par, sparse_hist);
    assert(sparse_abs.getCount(-5) == 12);
    assert(sparse_abs.getCount(7) == 8);
    assert(sparse_abs.getCount(12) == 5);
    assert(sparse_abs.getCountSum() == 25);
    assert(sparse_abs_par.getCount(-5) == 12);
    assert(sparse_abs_par.getCountSum() == 25);

    std::cout << "absHistogramTest passed: dense sum = " << dense_abs.getCountSum()
              << ", sparse sum = " << sparse_abs.getCountSum() << '\n';
}

int main()
{
    TinyDIP::Timer timer1;
    absTest<int>(-10);
    absTest<float>(-10.0);
    absTest<double>(-10.0);
    absRGB_DOUBLETest(TinyDIP::RGB_DOUBLE{ -1.0, -2.0, -3.0 });
    absHistogramTest();
    return EXIT_SUCCESS;
}
