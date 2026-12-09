# Contributing

Thanks for helping. Issues and pull requests are welcome, especially:

* benchmark results from phones other than the Galaxy S24 family (run `spike/run_spike.sh`, attach the JSON)
* NPU support for other Snapdragon generations (the `excludes` list in `app/build.gradle.kts`)
* faster camera frame conversion, tracking between detector frames, and thermal threshold tuning

## Before you open a pull request

1. Run the tests:
   ```bash
   cd app && ./gradlew testDebugUnitTest
   PYTHONPATH=toolkit/src pytest toolkit/tests
   ```
2. A bug fix comes with a test that fails before the fix and passes after it.
3. A speed claim comes with the bench JSON from the app (`files/bench/<tag>.json`), the phone model,
   the NPU mode (`npu_perf`), whether it was plugged in, and the median over a run of at least 60 s.
   Emulator numbers are not performance numbers.
4. Keep the license rules in `MODELS.md`: no weights under non commercial, research only or AGPL terms
   in the repo, the APK or a release, and never commit model files (`*.tflite`, `*.onnx`, `*.pt`).
5. Never commit signing keys, `keystore.properties`, `local.properties` or phone results
   (`spike/results/`); git ignores them.

## Style

Kotlin follows the official style (`kotlin.code.style=official`). Python targets 3.10 or later. Keep
comments about why, and put measured numbers in `docs/STATUS.md` with the date and the device.

By contributing you agree that your contribution is licensed under the MIT license of this repository.
