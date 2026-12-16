# What the test measures

Each model is a 205,805,888-byte GPT-2 small model. Both are resident during measurement. They share a byte-identical suffix on disk. Field Meter reconstructs each model in memory and verifies its full SHA-256 digest before loading. The four .part files are data. See source/meter/panel.hpp for both expected hashes. Model and library notices are in licenses/.

The program runs four inference threads on one request at a time. A quick check warms up once per model and measures two prompt pairs. A full test warms up three times per model and measures 24 fixed prompt pairs in balanced order. There are 64 input and 32 greedy generated tokens per request. Prefill includes the first generated token. The remaining 31 come from cached decoding. Prompt tokenization, loading, display, warmup and time between requests are excluded. Outputs are hashed. The prompts are original synthetic workload text, so this test cannot establish task accuracy or model quality. The [separate quality study](https://github.com/grapheneaffiliate/precisiongpt/tree/v1.1.0/research/v11/field) reports teacher divergence and accuracy separately.

## Ordinary timing and a longer sensor pass

T runs ordinary requests. E first runs ordinary requests and then repeats each phase eight times per prompt and model, reusing the same weights. The program checks generated token consistency across repetitions and passes. The longer pass is a throughput experiment with different cache and thermal behavior. Real latency, including p95, and token rates in the E report come from the first pass. The sensor estimate comes from the second. For each model divide gross package joules by the number of generated tokens including repetitions. Divide cached-phase joules by 31 per repeat for the decode-only figure. No idle subtraction is applied. CPU package energy includes unrelated package activity. It excludes other rails and wall-socket losses.

For an average time t seconds to run one prompt on both models, allow roughly 27t for T or 219t for E, plus setup. The E forecast assumes the same per-repeat speed as Q. Windows requests temporary protection against idle sleep during execution. The program never changes a power plan. It never shuts down any app or service.

Use one continuous HWiNFO CSV below 128 MiB with Date, Time and exactly one CPU Package Power [W] column. The estimator assumes each wattage is an accurate average over the preceding sample interval. Verify the averaging interval and logging delay independently. The default 100 ms timestamp allowance is an assumption. The estimate prorates overlaps. Conditional lower and upper values count fully contained or all touched intervals under this allowance. Sensor bias and unobserved delay can invalidate them. The reader rejects gaps over 500 ms in measured windows, clock jumps, insufficient coverage, fewer than three complete inner samples, and recognized positive thermal throttling flags. Check the actual sensors yourself. A CSV cannot authenticate a measurement. Quick checks and external estimates cannot establish an energy record.

## Linux and optional direct metering

Use a 64-bit Haswell-compatible CPU with AVX2, FMA, BMI1/2, LZCNT, POPCNT and F16C, and compatible glibc and libstdc++. In an extracted folder run

    chmod +x FieldMeter-Linux
    ./FieldMeter-Linux --quick
    ./FieldMeter-Linux --timing

For direct measurement on a quiet physical host, use an existing readable Linux powercap package energy_uj file. Inspect CPU topology with lscpu -e=CPU,CORE,SOCKET. Pin to four CPU IDs on four physical cores of one socket. Verify the matching package-N name and max_energy_range_uj. Supply a conservative physical upper bound on watts covering transients and turbo. TDP alone is insufficient. Substitute actual values for the three uppercase placeholders below. Leave permissions and system security intact. Without a trusted bound or accessible package counter, use timing only.

    taskset -c CPUS ./FieldMeter-Linux --timing --energy-uj COUNTER_PATH --max-watts WATTS

For each phase, the maximum possible energy must stay below half the wrap range and the observed delta must be positive and no greater than that physical limit. There is no validation of counter calibration or workload isolation. The full direct test uses ordinary requests. For a positive initial screen, require the upper 95% paired bootstrap endpoint for total CPU package J/generated token ratio below 0.95 and observed p95 latency ratio at most 1.05. Ratios divide the four-basis result by the earlier four-matrix result. The 20,000 paired bootstrap draws resample 12 two-prompt blocks preserving both orders. Intervals address prompt variation only. Confirm quality on a separate workload, repeat the experiment independently and account for multiple comparisons. No speed or energy claim follows from this kit.

## Build and validation

See source/BUILD.md. The Windows executable was tested via Wine on Linux. Native Windows operation and physical energy readings need local validation. The static programs are unsigned. The offline results reader uses no remote libraries. No software in this folder installs a driver or service.
