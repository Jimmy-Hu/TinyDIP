/* Developed by Jimmy Hu */

#include <cstdlib>
#include <execution>
#include "../base_types.h"
#include "../basic_functions.h"
#include "../image.h"
#include "../image_operations.h"
#include "../timer.h"
#include "dct3_test_common.h"

template <class T>
void multipliesParallelTest(const std::size_t start, const std::size_t end)
{
    for (std::size_t i = start; i <= end; ++i)
    {
        const auto test_input = make_dct2_test_image<T>(i, i);
        const auto expected = TinyDIP::pixelwise_multiplies(test_input, test_input);
        const auto actual = TinyDIP::pixelwise_multiplies(std::execution::par, test_input, test_input);
        M_Assert(actual == expected, "Parallel pixelwise_multiplies mismatch.");
    }
}

int main()
{
    TinyDIP::Timer timer1;
    multipliesParallelTest<int>(1, 20);
    multipliesParallelTest<long>(1, 20);
    multipliesParallelTest<float>(1, 20);
    multipliesParallelTest<double>(1, 20);
    return EXIT_SUCCESS;
}
