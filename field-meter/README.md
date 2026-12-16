# Run the PrecisionGPT power test on one PC

[**Download Field Meter 1 for Windows or Linux x64**](https://github.com/grapheneaffiliate/precisiongpt/archive/refs/tags/field-meter-v1.zip) · [What it measures](https://github.com/grapheneaffiliate/precisiongpt/blob/field-meter-v1/METHOD.md) · [Source](https://github.com/grapheneaffiliate/precisiongpt/tree/field-meter-v1/source) · [Checksums](https://github.com/grapheneaffiliate/precisiongpt/blob/field-meter-v1/SHA256SUMS.txt)

This is a 241 MB download. Both GPT-2 small models and a local results reader are inside. Field Meter compares the earlier four-matrix model with the new four-basis model. Each reconstructed file is 205,805,888 bytes. The test runs offline on four CPU threads. Use a Haswell-compatible processor with AVX2, F16C, FMA, BMI1/2, LZCNT and POPCNT. An i7-7700 supports those instructions.

## Start on Windows

1. Right-click the ZIP, choose **Extract All**, then open the extracted folder. Leave the four .part files beside **FieldMeter.exe**. Windows builds are unsigned. Follow local security policy and keep protections on.
2. Open **FieldMeter.exe**, type **Q**, then press **Enter**. Regular apps can stay open. The quick check prints a time estimate for this PC. Press Enter to exit.
3. For the full test, save your work. Pause active tasks, downloads, sync and video. Keep Windows services and security software running. Leave a coding assistant idle. Let the PC cool down. A dark monitor is fine. Avoid sleep.
4. In **HWiNFO64 Sensors**, find **CPU Package Power [W]**. The temperature channel in °C cannot measure energy. Set sensor and logging intervals to **100 ms**, use English headers and start logging to a fresh CSV. If watts are unavailable, choose **T** for timing alone.
5. Wait five seconds, open FieldMeter again and choose **E**. This includes ordinary timing plus a longer pass for the log. It warns when CPU activity averages 10% or more during the initial five-second check. You can recheck or cancel. Leave the PC alone while it runs. **Ctrl+C** stops a test. Stop if the CPU reports thermal throttling.
6. Wait five seconds after **DONE**, then stop HWiNFO logging. Open **Results.html**. Select **runs.csv** from the new **Power-…** folder and the corresponding HWiNFO log. Click **Check results**. Keep raw sensor logs private.

See [START-HERE.txt](https://github.com/grapheneaffiliate/precisiongpt/blob/field-meter-v1/START-HERE.txt) for details. A power log estimates CPU package energy. It cannot establish a wall-power record. A suitable direct package counter, repeated measurements and an independent check of quality are needed for a stronger claim. Windows validation used Wine on Linux. A native Windows power measurement is still pending.

## Optional instructions for a local coding assistant

Copy this block into the assistant on the test PC.

> Prepare PrecisionGPT Field Meter 1 in a new folder under Downloads. Use the official archive at https://github.com/grapheneaffiliate/precisiongpt/archive/refs/tags/field-meter-v1.zip . Download and extract the ZIP once. Keep all data files together. Verify the SHA-256 of SHA256SUMS.txt is 862cc5d549ec9ef237a32f2e4531ea1d7ab14fa1dde79fad4fdca1deea29e924 and verify every file against that list. FieldMeter.exe should have SHA-256 5823c50492d97dca9c7291a177cc82088d10e23a9d54f8a680f243ca87d8ced7. If verification fails or Windows blocks execution, stop and explain. Use no admin rights or policy exceptions. Run only FieldMeter.exe --quick. Tell me the full-test time estimate and show me the extracted folder. Check which ordinary apps are actively using the CPU and tell me what I could pause safely. Do not close, suspend, kill or uninstall anything. Leave my files, Windows services, security software, power settings and drivers alone. Explain where to start CPU Package Power [W] logging in HWiNFO and how to start E manually. Then stop all your own active work. Do not monitor the benchmark in the background or upload my logs.

The pinned [kit commit](https://github.com/grapheneaffiliate/precisiongpt/tree/138b04d67d78c3bc3abe4ddb9bee0b02a1839c95) is separate from the original v1.1.0 release. GitHub can regenerate ZIP compression, so verify the file hashes inside the extracted folder.
