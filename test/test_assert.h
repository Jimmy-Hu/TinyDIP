/* Developed by Jimmy Hu */

#ifndef TINYDIP_TEST_ASSERT_H
#define TINYDIP_TEST_ASSERT_H

#include <cstdlib>
#include <iostream>
#include <string_view>

//  Adapted from https://stackoverflow.com/a/37264642/6667035
#ifndef NDEBUG
#   define M_Assert(Expr, Msg) \
    M_Assert_Helper(#Expr, Expr, __FILE__, __LINE__, Msg)
#else
#   define M_Assert(Expr, Msg) ((void)0)
#endif

inline void M_Assert_Helper(
    const char* const expr_str,
    const bool expr,
    const char* const file,
    const int line,
    const std::string_view msg)
{
    if (!expr)
    {
        std::cerr << "Assert failed:\t" << msg << "\n"
                  << "Expected:\t" << expr_str << "\n"
                  << "Source:\t\t" << file << ", line " << line << "\n";
        std::abort();
    }
}

#endif // TINYDIP_TEST_ASSERT_H
