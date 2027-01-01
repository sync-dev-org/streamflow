# CDA-VSR and SPANv2 checkpoints and engine cache

Each distribution records the native C++ application and component versions in `share/streamflow/release.json`. See [Included component versions](#included-component-versions). The Linux deb and application archive and the Windows zip and installer contain no model weights or TensorRT engines.

For both CDA-VSR and SPANv2, pass the training export directory containing `weights.safetensors` and `manifest.json` with `--inference-weights PATH` or set `inference.weights` in YAML. The process resolves relative argument paths from its current directory and relative YAML model paths from the configuration file's directory. Do not supply an engine path. The companion builds missing engines and manages the cache.

For both CDA-VSR and SPANv2, streamflow rejects a single file path when creating the model and exits with code `2`. If you set both `inference.input_width` and `inference.input_height`, streamflow rejects the file path before it starts receiving input. If you omit one or both dimensions, streamflow rejects the file path after receiving the first frame and before running inference.

## Included component versions

Each distribution records its own component versions in `share/streamflow/release.json` inside the native prefix. Read this file to find the versions of the distribution you installed; [USAGE.md](USAGE.md) lists its location for the Linux deb and archive and the Windows installer and zip.

The file is JSON. `version` is the streamflow version and `source_commit` is the source commit it was built from. `packages` lists the packages the prefix is assembled from, each written as `name/version#revision`. `tensorrt_version` is the TensorRT SDK version used for the build. TensorRT itself is not included in the prefix and remains a host prerequisite; see [INSTALL.md](INSTALL.md). The license and origin records of each package are in `share/streamflow/packages/<name>/`.

## Prepare a CDA-VSR checkpoint

Download the separate `cda-vsr-x2.tar.gz` asset and the Release's `SHA256SUMS`. Verify the archive against `SHA256SUMS` before extracting it as described in [INSTALL.md](INSTALL.md). Set `inference.weights` to the extracted `cda-vsr-x2` directory.

CDA-VSR requires a checkpoint trained with residuals normalized by the luma black-to-white range and exported by the checkpoint producer. The safetensors header metadata must contain `cda_vsr.residual_unit` with the exact string value `luma-range`.

Use the complete training export. The `kind` in `manifest.json` must be `inference_weights`. The scale in that file must match the tensor shapes and the optional `cda_vsr.scale` header value. If you have only a single safetensors file, ask the producer to export the checkpoint again. Copying the old file into a directory or renaming it does not create a valid export.

Keep both files together and unchanged. Checkpoints without `cda_vsr.residual_unit=luma-range` are rejected at startup. Converting a file format, extracting `params_ema`, or manually adding metadata does not establish compatible training or replace the producer's export. The export must apply any training-specific weight adjustments. Preserve all producer-written metadata when copying the checkpoint.

The CDA-VSR companion checks the following before opening an engine:

- `cda_vsr.residual_unit` must be `luma-range`. Absent metadata, a missing key, or any other value is rejected. streamflow reports checkpoint or inference preparation failures as startup errors on standard error and exits with code `2`.
- `cda_vsr.gate`, when present, must be `sigmoid`. An absent gate key selects the `1 + w` gate. Preserve the producer's choice; other values are rejected before reading tensor values or writing a cache.
- Exactly one weight set must be present. The module recognizes sets by the documented tensor names under a common prefix such as `params.` or `params_ema.`, or without a prefix. Multiple sets, incomplete additional sets, or no sets are rejected with the detected set names. Supply the single inference set selected and exported by the producer.
- The header shape of `upconv1.weight` determines the positive integer scale. Engine building additionally validates the tensor names, shapes at that scale, and float32 dtypes. A successful header query alone does not establish that all weights are valid.

For a compatible checkpoint, select CDA-VSR as follows. Replace the path with the producer's export directory.

```yaml
inference:
  type: cda-vsr
  weights: models/cda-vsr-x2
  precision: fp16
```

CDA-VSR requires an input module that supplies motion vectors and residuals. LMS input provides this data. streamflow rejects an incompatible input/model combination before taking the first frame.

## Prepare a SPANv2 checkpoint

Obtain a compatible SPANv2 training export separately from its producer. Follow the producer's verification instructions and extract the archive if supplied in that form. Select `inference.type: spanv2` and set `inference.weights` to the directory containing both `weights.safetensors` and `manifest.json`. The standard native prefix includes the SPANv2 module. The inference runtime does not require PyTorch.

```yaml
inference:
  type: spanv2
  weights: models/spanv2-x2
  precision: fp16
```

Keep both exported files together and unchanged. If you have only a single SPANv2 safetensors file, obtain the training export directory from the producer and set `inference.weights` to that directory.

`inference.weight_prefix` is not accepted for any model.

## Engine preparation and cache

The standard prefix includes CDA-VSR, SPANv2 and tensoracle. The host supplies TensorRT; see [INSTALL.md](INSTALL.md). Provide a compatible NVIDIA GPU and driver/runtime for CUDA 13. At startup, each companion looks for a compatible engine in the cache. If it cannot find one, it builds an engine from the checkpoint, which takes time and requires the GPU. Checkpoints and engines remain external to the distribution files.

On Linux, the cache is located at `$XDG_CACHE_HOME/tensoracle/v3`, or `~/.cache/tensoracle/v3` when `XDG_CACHE_HOME` is unset. On Windows, it is located at `%XDG_CACHE_HOME%\tensoracle\v3`, or `%USERPROFILE%\.cache\tensoracle\v3` when `XDG_CACHE_HOME` is unset. A different checkpoint, input size, precision, GPU, or TensorRT environment may require another build. CDA-VSR uses separate engines for initializing temporal state and carrying state forward. streamflow prepares the selected model on `pipeline.cuda_device` (default `0`) and the companion manages missing engines through tensoracle. Keep the cache writable by the account running streamflow; normal operation does not require root.

CDA-VSR 0.30.6 and SPANv2 0.20.0 use tensoracle 3.10.0 to rebuild a damaged engine or one whose recorded conditions differ from the request. A successful rebuild replaces the cached engine. If the build fails, preparation reports the error and preserves the old file. Both models still reject engines whose inputs or outputs violate the model contract.

If a saved engine is undamaged but TensorRT cannot load it, for example because memory is short, preparation stops with an error and leaves the saved engine in place. The message gives the file path and TensorRT's diagnostic. Correct the cause that the diagnostic reports, then start streamflow again. If memory is short, free memory on the host or GPU first.

**Prepare engines while the GPU is idle.** An engine built while other work is using the GPU can run slower, and the cache keeps reusing it. On an RTX A6000, SPANv2 x2 engines (fp16, 960x540 input) took 27.2-27.4 ms per frame when built on an idle GPU and 27.6-31.3 ms when built while other inference was running. Three engines were built for each condition. CDA-VSR has not been measured. Stop other GPU work before the first run and before the first run after an update that rebuilds engines. To replace an engine built on a busy GPU, stop streamflow, set `XDG_CACHE_HOME` to a new, empty directory, start streamflow while the GPU is idle, and keep using that directory for subsequent runs.

**Upgrading CDA-VSR from 0.28.2 or earlier.** CDA-VSR 0.29.0 and later ignore engines saved by those versions. Allow time for the first run with each combination of weights, input size and precision to rebuild the engines. You can leave the old files in place.

**Upgrading SPANv2 from 0.19.0 or earlier.** SPANv2 0.20.0 does not reuse `fp16` engines saved by earlier versions. The first run with each combination of weights and settings builds a new engine, so allow time for it and keep the GPU idle. You can leave the old files in place. Engines saved by 0.20.0 remain usable in later versions that embed the same TensorRT plugin and define the same network.

**Upgrading SPANv2 from tensoracle 3.1.0 or earlier.** If a path to your weights included a symbolic link followed by `..`, two different files may have shared one cached engine. Before the first run after upgrading, remove the saved engines for all affected weights, including any loaded through a direct path. If you cannot identify those engines, set `XDG_CACHE_HOME` to a new, empty directory and keep using it for subsequent runs.

`inference.precision` defaults to `fp16`; `fp32` is also accepted. Set both `inference.input_width` and `inference.input_height` to the actual input size to prepare inference before starting input reception. When dimensions are omitted, streamflow determines them from the first frame and prepares inference then. Subsequent frames must match that input size. `output.width` and `output.height` set the final output size independently.

To prepare engines before reception, set both `inference.input_width` and
`inference.input_height` in the configuration to the actual incoming dimensions,
then start the native application with `streamflow --config settings.yaml`.
With the Linux archive or the Windows zip, replace `streamflow` with the
absolute path to `prefix/bin/streamflow` or `bin\streamflow.exe`.
Startup performs preparation and reports any checkpoint or engine errors. No
Python environment or separate Python engine-building command is required.
See [usage](USAGE.md) for configuration and shutdown, and
[known limitations](KNOWN_LIMITATIONS.md) for the measured scope.

Copyright © 2026 minamikik / sync.dev. All rights reserved.
