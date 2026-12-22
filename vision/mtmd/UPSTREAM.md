# Nano picture encoder source

Imported from [llama.cpp tools/mtmd at 3ea58b12](https://github.com/ggml-org/llama.cpp/tree/3ea58b123c87a5a9f414fd9cd7476092655e6b8f/tools/mtmd)
under the [MIT license](LICENSE). The import includes the library sources
and headers, `debug/mtmd-debug.h` and `models/`. The CLI and upstream build
files are excluded.

[Our build](../CMakeLists.txt) compiles these sources into `bin/sfnx-vision`
for Nano. The matching llama.cpp checkout supplies llama, ggml, private
headers and support code. Qwen builds still use their own upstream mtmd.

The local changes use the configured include path for llama headers,
place Pixtral weights on three GPUs when requested and keep the extra
backends alive for the ggml scheduler. See [placement and checks](../split/README.md).

For an update, compare the library files with the pinned upstream tree,
preserve the local changes, update the checkout revision in CI and the
build instructions together, then repeat the embedding and HTTP checks.
