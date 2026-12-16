// Baseline instruction set for the CPU check. Model code targets Haswell.
#include <cstdio>
int precision_main(int argc, char **argv);
int main(int argc, char **argv) {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("f16c") || !__builtin_cpu_supports("bmi2") ||
        !__builtin_cpu_supports("bmi") || !__builtin_cpu_supports("popcnt") ||
        !__builtin_cpu_supports("lzcnt")) {
        std::fputs("This build needs a 64-bit Haswell-compatible processor with AVX2, FMA, F16C "
                   "and BMI2.\n",
                   stderr);
        if (argc == 1)
            std::getchar();
        return 2;
    }
    return precision_main(argc, argv);
}
