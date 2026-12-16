/* Developed by Jimmy Hu */

#include <cstdlib>
#include <iostream>
#include "../base_types.h"
#include "../basic_functions.h"
#include "../image.h"
#include "../image_operations.h"
#include "../timer.h"
#include "dct3_test_common.h"

void dct2Test()
{
    std::cout << "dct2Test program...\n";
    const auto test_input = make_dct2_test_image<double>(10, 10);
    test_input.print();
    TinyDIP::dct2(test_input).print();
}

int main()
{
    TinyDIP::Timer timer1;
    dct2Test();
    return EXIT_SUCCESS;
}
