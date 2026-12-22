#pragma once
namespace fnx {
template<class F0, class F1, class F2, class F3, class F4, class F5, class F6, class F7, class F8>
void run_graph(F0 mix, F1 prepare, F2 experts, F3 read, F4 up, F5 down, F6 latent, F7 sum, F8 wait) {
    mix();
    sum(N, 0, true);
    prepare();
    experts();
    wait();
    sum(LAT, N, true);
    read();
    up();
    down();
    wait();
    sum(N, 0, true);
    latent();
    wait();
}
}  // namespace fnx
#define FNX_SHARED_ROWS 683
#define FNX_SHARED_LT 1
namespace fnx {
template<class F0, class F1, class F2, class F3, class F4, class F5, class F6, class F7, class F8, class F9>
void run_shared(F0 mix, F1 prepare, F2 experts, F3 read, F4 project, F5 reduce, F6 latent, F7 sum, F8 wait, F9 gather) {
    mix();
    sum(N, 0, true);
    prepare();
    experts();
    wait();
    sum(LAT, N, true);
    read();
    project();
    wait();
    reduce();
    gather();
    latent();
    wait();
}
}  // namespace fnx

#define FNX_ATTENTION_COSTS 1
namespace nano_cost {
constexpr int savings[][10] = {
    {425, 416, 665, 895, 1019, 859, 1531, 1476, 1588, 1745},
    {614, 590, 951, 1274, 1473, 1635, 2121, 2078, 2325, 2561},
    {781, 857, 1338, 1717, 2096, 2206, 2925, 2874, 3355, 3603},
    {1047, 1077, 1728, 2095, 2641, 2766, 3639, 3609, 4240, 4495},
    {1413, 1444, 2628, 3088, 3865, 4022, 5352, 5315, 6272, 6561},
};
constexpr int history[] = {16384, 49152, 98304, 147456, 294912};
constexpr int copy_ns = 793;
}

#define FNX_FLIGHT_LAYERS 40
inline constexpr unsigned long long flight_masks[] = {0x0ULL, 0x100000ULL, 0x40000400ULL, 0x200100080ULL, 0x802008020ULL, 0x1010101010ULL, 0x2040820408ULL, 0x2084104208ULL, 0x2108421084ULL, 0x4221110884ULL, 0x4444444444ULL, 0x4889112224ULL, 0x4912449124ULL, 0x4924924924ULL, 0x9249292492ULL, 0x9292929292ULL, 0x94a5294a52ULL};

#define FNX_MIXER_EXCHANGE 512
#define FNX_ATTENTION_ROWS 864
