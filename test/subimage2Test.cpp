/* Developed by Jimmy Hu */

#include <cstdlib>
#include "../base_types.h"
#include "../basic_functions.h"
#include "../image.h"
#include "../image_operations.h"
#include "../timer.h"
#include "dct3_test_common.h"

template <typename T>
void subimage2Test(const std::size_t sizex = 3, const std::size_t sizey = 3)
{
    auto image2 = make_bicubic_test_image<T>(sizex, sizey, 12, 12);
    image2 = TinyDIP::subimage2(image2, 0, 3, 0, 2);
    image2.print();
    M_Assert(image2.getWidth() == 4 && image2.getHeight() == 3, "subimage2(0, 3, 0, 2) dimensions must be 4x3.");
}

int main()
{
    TinyDIP::Timer timer1;
    subimage2Test<int>();
    subimage2Test<long>();
    subimage2Test<float>();
    subimage2Test<double>();
    return EXIT_SUCCESS;
}
