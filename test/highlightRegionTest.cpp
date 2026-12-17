/* Developed by Jimmy Hu */

#include <cstdlib>
#include <iostream>
#include "../base_types.h"
#include "../basic_functions.h"
#include "../image.h"
#include "../image_operations.h"
#include "../timer.h"
#include "test_assert.h"

constexpr void highlightRegionTest()
{
    TinyDIP::Image<TinyDIP::RGB> image(32, 32);
    constexpr TinyDIP::RGB background{ 10, 20, 30 };
    constexpr TinyDIP::RGB border_color{ 200, 100, 50 };
    image.setAllValue(background);

    const auto highlighted = TinyDIP::highlight_region(
        image,
        8, 22, 8, 22,
        2,
        border_color.channels[0],
        border_color.channels[1],
        border_color.channels[2]
    );

    M_Assert(highlighted.getWidth() == 32 && highlighted.getHeight() == 32,
             "Highlighted image dimensions must match input.");
    M_Assert(highlighted.at(8, 8) == border_color,
             "Top-left border pixel must have the highlight color.");
    M_Assert(highlighted.at(22, 22) == border_color,
             "Bottom-right border pixel must have the highlight color.");
    M_Assert(highlighted.at(15, 15) == background,
             "Interior pixel outside border width must remain unchanged.");
    M_Assert(highlighted.at(0, 0) == background,
             "Exterior pixel outside highlight region must remain unchanged.");
}

int main()
{
    TinyDIP::Timer timer1;
    highlightRegionTest();
    std::cout << "highlightRegionTest passed successfully.\n";
    return EXIT_SUCCESS;
}
