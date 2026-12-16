# Build the CPU program on x86-64 Linux

Use CPython 3.12, CMake, Ninja, a recent GCC/G++ and binutils. For the
Windows build add the POSIX variant of the MinGW-w64 x86-64 cross tools.
Run in the directory containing this file.

    python3 fetch_ggml.py
    bash native/build.sh linux
    bash native/build.sh windows

The final command is optional. The fetcher verifies the SHA-256 of the
llama-cpp-python 0.3.16 source archive before extracting its GGML directory.
Only the source fetch requires network access. The above targets compile GGML and the optional standalone upstream completion program. Use these additional steps from source/ for Field Meter.

    bash meter/build.sh linux ..
    bash meter/build.sh windows ..
    python3 meter/assemble.py
    node meter/test_analysis.js

The Windows build is optional. The two meter programs and Results.html are written to meter/. Put them next to the four model parts. Unit tests run entirely in memory with invented sensor values. They check numerical and rejection behavior only. The prepared panel.hpp is included. To independently regenerate it with the Python tokenizers package installed, run meter/panel.py with the pinned GPT-2 inputs/tokenizer.json from the reproduction engine in the working directory. The source fetcher, compiler paths and time stamps can affect binary hashes. Rebuilds need functional verification.
