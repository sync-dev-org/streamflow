# Using streamflow

This reference describes the native C++ application in the distribution that contains this reference. streamflow selects an input module, inference, and an output module through command arguments and an optional YAML configuration file. Each pipeline process handles one stream on one GPU. The native prefix includes LMS and NDI input/output, CDA-VSR and SPANv2. SRT input/output and SDI are not available in the standard distribution. See the [installation guide](INSTALL.md) for prerequisites and installation, [ENGINE.md](ENGINE.md) for checkpoint requirements, and [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) for the measured scope and operational limitations.

streamflow is distributed for Linux x86_64 (Ubuntu 24.04 or later, including WSL2) as a deb and an archive, and for Windows x86_64 as a zip and an installer. Verify the selected package against the Release's `SHA256SUMS` as described in [INSTALL.md](INSTALL.md).

For CDA-VSR x2, verify the separate `cda-vsr-x2.tar.gz` against the same `SHA256SUMS`, extract it and set `inference.weights` to the extracted `cda-vsr-x2` directory. For SPANv2, obtain the training export separately from its producer, verify it and extract it if needed. For either model, pass the directory containing both `weights.safetensors` and `manifest.json` to `--inference-weights` or `inference.weights`.

| Distribution | Executable | Version record |
|---|---|---|
| Linux deb | `/opt/streamflow/bin/streamflow`, callable as `/usr/bin/streamflow` | `/opt/streamflow/share/streamflow/release.json` |
| Linux archive | `prefix/bin/streamflow` in the extracted directory | `prefix/share/streamflow/release.json` in the extracted directory |
| Windows installer | `bin\streamflow.exe` in the installation folder (by default `C:\Program Files\streamflow`), added to the system PATH | `share\streamflow\release.json` in the installation folder |
| Windows zip | `bin\streamflow.exe` in the extracted `streamflow-<version>-windows_x86_64` folder | `share\streamflow\release.json` in the extracted folder |

`version` in `release.json` is the version of the installed distribution; [ENGINE.md](ENGINE.md#included-component-versions) describes the other fields. In the commands below, replace `streamflow` with the absolute path to the executable when using the archive or the zip. Neither executable requires a Python environment, uv, or a CUDA Toolkit installation. The pipeline requires TensorRT and the NVIDIA driver. The control client runs independently of the GPU libraries. A Windows host also requires the Microsoft Visual C++ Redistributable (x64).

## Startup arguments

Start a pipeline with arguments (replace the ID and checkpoint path with actual values):

```bash
streamflow --input-type lms --input-option connection.id=abc-defg \
  --input-option "connection.password=''" --input-option connection.channel=1 \
  --inference-type spanv2 --inference-weights /path/to/spanv2-x2 \
  --inference-option input_width=960 --inference-option input_height=540 \
  --output-type ndi --output-option source_name=streamflow --output-width 1920 --output-height 1080 --output-audio-enabled
```

| Argument | Configuration key | Meaning |
|---|---|---|
| `--input-type TYPE` | `input.type` | Input module (required). |
| `--output-type TYPE` | `output.type` | Output module (required). |
| `--inference-type TYPE` | `inference.type` | Inference module (required). |
| `--inference-weights PATH` | `inference.weights` | Training export directory (required). A relative argument path starts at the current directory. |
| `--output-width WIDTH`, `--output-height HEIGHT` | `output.width`, `output.height` | Positive output dimensions (required). |
| `--output-audio-enabled[=BOOL]` | `output.audio.enabled` | Without a value, enable audio output. Use `=true` or `=false` to set it explicitly. |
| `--pre-buffer-capacity-frames N` | `pipeline.pre_buffer_capacity_frames` | Positive pre buffer capacity in frames; default `4`. |
| `--post-buffer-capacity-frames M` | `pipeline.post_buffer_capacity_frames` | Positive capacity M in waiting frames, at least N; omitted: N + 3. |
| `--output-delay-frames N` | `output.delay_frames` | Positive playout delay in frame periods; default `2`. |
| `--cuda-device N` | `pipeline.cuda_device` | Non-negative GPU index visible to the process; default `0`. |
| `--input-option KEY=VALUE` | `input.KEY` | Input setting; repeat for multiple settings. |
| `--output-option KEY=VALUE` | `output.KEY` | Output setting; repeat for multiple settings. |
| `--inference-option KEY=VALUE` | `inference.KEY` | Inference setting; repeat for multiple settings. |
| `--config CONFIG` | — | Optional YAML preset. |
| `--control-endpoint ENDPOINT` | `control.endpoint` | Enable local control at this socket path or named pipe. Omitted: disabled. Startup only. |
| `--stage-trace-path PATH` | `diagnostics.stage_trace.path` | Write processing boundary timestamps to this file at shutdown. |
| `--stage-trace-capacity N` | `diagnostics.stage_trace.capacity` | Positive recording capacity; default `9000`. See diagnostics below. |
| `-h`, `--help` | — | Display usage and exit. |
| `--version` | — | Print the distribution version and exit. |
| `--settings-schema` | — | Print the settings catalog as JSON and exit. |

Use dotted option keys such as `connection.channel`. Values follow the same YAML scalar types as the configuration file: `connection.channel=3` is an integer, `audio.enabled=true` is a boolean, and `"connection.password=''"` supplies an empty string. Shell quotes group an argument; retain YAML quotes inside it to force a string, for example `--output-option "source_name='true'"`. `--input-type=lms` and other `--option=value` spellings are also accepted. Unknown arguments are rejected.

For a dedicated boolean argument, omit the value for `true` or attach a YAML boolean with `=`. For example, `streamflow --config settings.yaml --output-audio-enabled=false` disables audio even when the file enables it. YAML 1.1 boolean spellings such as `off` and `TRUE` are also accepted. Non-boolean values, including `1`, `null`, an empty value, and a quoted YAML string such as `'false'`, are rejected with the configuration key and exit code `2`. A separate argument such as `--output-audio-enabled false` is not accepted; use `--output-audio-enabled=false`.

Arguments override the same settings in `--config`, regardless of the location of `--config` in the command. For repeated assignments to the same key, the last argument wins. Omitted settings use the defaults below. Every required setting must come from arguments or the file, including connection settings required by the selected module. All configuration settings can also be supplied through arguments. Copy [settings-example.yaml](settings-example.yaml) to `settings.yaml` for a complete preset, then run `streamflow --config settings.yaml`, or override part of it with `streamflow --config settings.yaml --output-width 1280 --output-height 720`.

The application reads the configuration file at startup. Restart it to reload an edited file. For changes supported during a run, see [Controlling a running pipeline](#controlling-a-running-pipeline). The Linux deb and archive also contain Windows batch files that assemble these arguments and start the Linux executable inside WSL2; see [INSTALL.md](INSTALL.md#windows-batch-files-for-wsl).

## Settings catalog

Use `streamflow --settings-schema` to obtain the machine-readable catalog of startup arguments and settings before starting a pipeline. To include definitions from selected components, pass their names as arguments:

```bash
streamflow --input-type lms --output-type ndi --inference-type cda-vsr --settings-schema
```

The command writes one JSON object to standard output and exits with code `0`, with no standard error output. The object is the same as the `result` of the IPC `settings.schema` method for those component names. With no names, it contains the native settings and core output definitions. A component without definitions or one that cannot be queried is identified in the catalog; the exit code remains `0`.

Like `--help`, the query reads component names from arguments, ignores unrecognized arguments, and does not read `--config` or validate the pipeline configuration. It does not create component instances, initialize CUDA, connect to an SDK, or open a control endpoint. `--settings-schema` takes no value; `--settings-schema=x` is an argument error. If both `--help` and `--settings-schema` are present, the first action encountered takes precedence.

## Controlling a running pipeline

Use `streamflowctl` from a second terminal on the same OS, under the same user account as the running pipeline. The client is beside `streamflow` in each distribution. The deb also provides `/usr/bin/streamflowctl`. On Windows the executable is `streamflowctl.exe`. Use the Linux client inside WSL2 for a pipeline running there.

Enable [local control](#control) when starting the pipeline. For example, with a working preset on Linux, run this in the first terminal.

```bash
streamflow --config settings.yaml --control-endpoint "$XDG_RUNTIME_DIR/streamflow/session-a.sock"
```

In the second terminal, give the client the same endpoint on every call.

```bash
endpoint="$XDG_RUNTIME_DIR/streamflow/session-a.sock"
streamflowctl --control-endpoint "$endpoint" info
streamflowctl --control-endpoint "$endpoint" status
streamflowctl --control-endpoint "$endpoint" watch --resync
```

For a native Windows pipeline, use the local named pipe selected at startup. This example uses PowerShell.

```powershell
$endpoint = '\\.\pipe\streamflow-session-a'
streamflowctl.exe --control-endpoint $endpoint status
```

Each call checks the server's protocol version, readiness and runtime ID. A successful `info` means the server accepts control requests. Use `status` to check the pipeline itself. The client prints one UTF-8 JSON-RPC response or notification per line on standard output. The initial connection check appears only for `info` or if the check fails. Diagnostics and operation keys go to standard error.

### Commands

Run `streamflowctl --help` for the argument list. Use `streamflowctl --control-endpoint ENDPOINT COMMAND [OPTIONS]` to send a request. The running pipeline decides which operations the selected modules and current state support.

| Command and options | Action |
|---|---|
| `info` | Show the server version, runtime ID, capabilities and limits. |
| `status` | Read the current state and effective settings once. |
| `watch [--resync]` | Print the initial snapshot and subsequent changes. With `--resync`, request another snapshot immediately after subscribing. |
| `settings [--input-type NAME] [--output-type NAME] [--inference-type NAME]` | Read the settings catalog, including definitions for the named modules. |
| `exchange --settings JSON` | Request a change to the input, output or inference module and its settings. Check the catalog's `application` field. Items marked `restart` take effect at the next startup. |
| `play`, `pause` | Start or pause playback. |
| `step-forward`, `step-backward` | Step one picture in the requested direction. |
| `seek --position N` | Request a source picture number. |
| `range --first N --last N` | Set both ends of the playback range. |
| `loop --repeat-count N` | Set the repeat count. |
| `replace-input-media --media PATH`, `replace-output-media --media PATH` | Switch the media of the selected input or output. Both commands accept the optional arguments below. |
| `stop` | Request that the pipeline stop. A successful response confirms the request. Check the process separately for completion. |
| `result --key JSON` | Look up the latest result for the original operation key. |

For either media command you can add `--options JSON`, `--position N`, `--first N --last N`, `--repeat-count N` or `--start-number N`. Supply both range endpoints together. Use decimal signed 64-bit integers for positions, range endpoints and the starting number, and an unsigned 64-bit integer for the repeat count. Use plain decimal digits without leading zeros or a plus sign. Zero, an empty string and an empty array are explicit values. Omit an option to leave it unspecified.

Pass `--settings` and `--options` as a single JSON array of typed entries. Each entry has a string `key` and a `value` object with `type` and `value`. Use a JSON string for `string`, a boolean for `bool`, a number for `real`, and JSON `null` for `null`. For `int64` and `uint64`, quote the decimal number as a JSON string, for example `{"type":"uint64","value":"0"}`.

```bash
streamflowctl --control-endpoint "$endpoint" settings --output-type ndi
streamflowctl --control-endpoint "$endpoint" exchange \
  --settings '[{"key":"output.type","value":{"type":"string","value":"ndi"}},{"key":"output.source_name","value":{"type":"string","value":"monitor"}}]'
```

During `watch`, a `runtime.changed` notification with `kind` set to `resync_required` triggers a fresh snapshot on the same subscription, even without `--resync`. Press Ctrl+C once to unsubscribe and wait for `subscribed: false`. On Linux, SIGTERM also requests this shutdown. A second interrupt ends the wait. Ending the subscription leaves the pipeline running.

### Operation keys and exit codes

For a change or stop request, the client writes the complete key as one JSON line on standard error **before sending the request**. The key contains `runtime` and `operation`, each with `high` and `low` unsigned 64-bit decimal strings. The client prints the first response and exits. A later `result` call can show further progress, such as the difference between an applied seek and a picture sent to the output. Check `outcome`, `confirmed`, `required`, the reported positions and any diagnostic.

For example, on a pipeline that supports seeking, save standard error to a fresh file. If the first line is a JSON key, use it unchanged for the lookup.

```bash
receipt=$(mktemp)
streamflowctl --control-endpoint "$endpoint" seek --position 42 2>"$receipt"
cat "$receipt"
key=$(head -n 1 "$receipt")
streamflowctl --control-endpoint "$endpoint" result --key "$key"
```

If the connection breaks, reconnect to the same endpoint and pass the original key, even if a different runtime has taken its place. Never replace the runtime ID in the key. An unknown result can mean that the operation ran and its record is no longer available. Sending the change again can perform it twice.

On PowerShell 7.3 or later with `Windows` or `Standard` native argument passing, enclose literal JSON in single quotes. Replace the example key with your saved key.

```powershell
streamflowctl.exe --control-endpoint $endpoint result --key '{"runtime":{"high":"1","low":"2"},"operation":{"high":"3","low":"4"}}'
```

In cmd.exe, wrap the argument in double quotes and write each embedded double quote as `\"`. In Windows PowerShell 5.1 or PowerShell's `Legacy` mode, use the same example with `--%` immediately after `streamflowctl.exe` and keep the pipe name literal.

```bat
streamflowctl.exe --control-endpoint \\.\pipe\streamflow-session-a result --key "{\"runtime\":{\"high\":\"1\",\"low\":\"2\"},\"operation\":{\"high\":\"3\",\"low\":\"4\"}}"
```

| Client exit code | Meaning |
|---|---|
| `0` | Successful query, confirmed unsubscribe, or an operation reported as `found` and `succeeded`. |
| `1` | JSON-RPC error, known refusal or failed operation. Inspect the response. |
| `2` | Invalid arguments. |
| `3` | Connection or communication failure, including an unconfirmed unsubscribe. |
| `4` | Unknown result, including a lost reply to a change that may have reached the server. Look up the saved key. |
| `5` | The operation was found and is pending. Check it later with `result`. |

If the client detects a write failure on standard output, it returns `4` after sending a change or stop request and `3` for a query or subscription.

## Configuration file

The top-level sections are `pipeline`, `input`, `inference`, `output`, and the optional `diagnostics` and `control` sections. Any section can be omitted from the file when its required settings are supplied by arguments. Items marked "Required" in the tables have no defaults. streamflow rejects unknown sections and unknown items for the standard modules. Additional modules receive their own settings as dotted keys and string values through the core; installing such modules is described below.

Item names in the tables are relative to each section. Use integers for integer settings, `true` / `false` for booleans, and a `"numerator/denominator"` string such as `"30000/1001"` for fractions. streamflow checks the types of supplied values and passes values such as connection settings and video formats to each companion for validation. Leave omitted items out of the file; do not specify `null`.

### `control`

| Item | Type | Default | Meaning |
|---|---|---|---|
| `endpoint` | Non-empty string | Omitted (disabled) | Local control endpoint, selected at startup. |

Set `--control-endpoint ENDPOINT` or `control.endpoint` to allow another process on the same OS to control this runtime. The argument overrides the file. Omitting both leaves local control disabled; an empty string is an error. Changing this setting requires stopping and restarting streamflow.

On Linux, supply an absolute Unix domain socket path. Its parent directory must belong to the current user and have mode `0700`; streamflow creates the immediate parent with that mode if it is missing. For example, add `--control-endpoint "$XDG_RUNTIME_DIR/streamflow/session-a.sock"` to the startup command. streamflow does not expand environment variables in YAML values. On Windows, supply the full local pipe name, for example `--control-endpoint "\\.\pipe\streamflow-session-a"`. The `\\.\pipe\` prefix is required; the name after it cannot contain a backslash. Both endpoints restrict connections to the running user.

```yaml
control:
  endpoint: /run/user/1000/streamflow/session-a.sock  # Linux: replace with your actual runtime directory
  # On Windows, replace the value above with: '\\.\pipe\streamflow-session-a'
```

If the endpoint cannot be opened, streamflow reports the endpoint and reason on standard error and exits with code `2` before the first frame. It does not replace an existing socket, file, or pipe. Normal shutdown permits reuse of the endpoint. A stale Linux socket left by forced termination is rejected; neither streamflow nor its launcher removes it automatically. Confirm that its process has ended before removing it, or choose another endpoint. Closing a control connection, reaching stdin EOF, or ending the launcher does not stop the pipeline.

### `pipeline`

| Item | Type | Default | Meaning |
|---|---|---|---|
| `cuda_device` | Non-negative integer | `0` | GPU index visible to the process. |
| `pre_buffer_capacity_frames` | Positive integer | `4` | Capacity of the pre buffer between the input module and thread P, in frames. |
| `post_buffer_capacity_frames` | Positive integer | `output.delay_frames + 3` | Capacity M in waiting frames, at least N. The last image retained for repeats is not counted. |

Use `--pre-buffer-capacity-frames`, `--post-buffer-capacity-frames`, and `--cuda-device` to set these values at startup, for example `streamflow --config settings.yaml --pre-buffer-capacity-frames 8 --post-buffer-capacity-frames 2 --cuda-device 0`. Arguments use the same value checks as the configuration file; invalid values stop startup with exit code `2` before the first frame.

For live input carrying receipt times, streamflow creates and owns both drop buffers. When full, each buffer drops the oldest frame together with its audio. Thread P takes frames from the pre buffer, runs inference and conversion to the output resolution, waits for GPU completion, and passes the result to the post buffer. The output module controls the send cadence and repeats the last image with silence when input is insufficient. `pipeline.exit_fifo_depth` is not an accepted setting.

The playout delay N sets the offset from the estimated input progression. Increasing capacity M above N keeps more early arrivals without changing that delay. A capacity below N stops startup and reports both settings and values.

### `input`

| Item | Type | Default | Meaning |
|---|---|---|---|
| `type` | String | Required | `lms` or `ndi`. |

#### LMS input

For `type: lms`, put connection settings in the `connection` mapping. streamflow passes the following settings to the LMS input module.

| Item | Type | Default | Meaning |
|---|---|---|---|
| `connection.id` | String | Required | LMS connection ID. Exactly 8 characters: three lowercase letters, a hyphen, and four lowercase letters (for example `abc-defg`). |
| `connection.password` | String | Required | LMS connection password. At most 8 ASCII characters; an empty value is allowed. Spaces and symbols are passed unchanged. |
| `connection.channel` | Integer `1..255` | Required | LMS channel. The channels a connection ID may use are set by that ID's LMS contract, and video and audio can allow different numbers of channels. For a video channel above the allowance, the LMS service accepts the connection and then reports `Channel has exceeded the allowed number!`; no video is delivered. |
| `fallback_frame_rate` | Positive fraction string | `"30000/1001"` | Fallback frame rate in frames/s when the HEVC VUI has no timing or its period is outside the eight values accepted by LMS input. |
| `decode.codec` | String `hevc` or `av1` | `hevc` | Codec of the received video. Must match the sender. See [AV1 over LMS](#av1-over-lms). |
| `decode.library` | String `nvdec` or `ffmpeg` | `nvdec` | Decoder library. `ffmpeg` decodes received access units in software on the receiving thread. The library stays fixed during a run. |
| `decode_capacity_frames` | Integer `1..65535` | `30` | Depth of the blocking buffer that holds encoded access units before decoding. With `nvdec`, also sets the number of decoder surfaces; with `ffmpeg`, only sets the queue depth. |
| `audio_trim_unit_samples` | Integer `0..48000` | `240` | Number of sample frames in one unit of audio trimmed by the receiving SDK, before multiplying by the channel count. `0` excludes the trimmed amount from the audio position. |
| `receive_delay_ms` | Non-negative integer | `120` | LMS receive latency in ms: how long the LMS SDK waits on the receiving side. |

`decode_capacity_frames` is the capacity for encoded access units arriving while decoding falls behind. The default of 30 is about 1 second at 29.97 fps. When decoding keeps up, the buffer is empty, so increasing its depth does not increase latency. Set the depth of the pre buffer that drops frames after decoding separately with `pipeline.pre_buffer_capacity_frames`. The LMS vendor SDK runs inside the streamflow process; if the SDK terminates abnormally, the streamflow process stops with it.

Select software decoding with `--input-option decode.library=ffmpeg` or `input.decode.library: ffmpeg` in the configuration file. This decoder cannot provide motion vectors or residuals, so pairing it with CDA-VSR fails before the first frame. Use a model such as SPANv2 that does not require them. To change the decoder library, stop streamflow and start it again with the new setting.

LMS input accepts VUI periods of `1/24`, `1001/24000`, `1/25`, `1/30`, `1001/30000`, `1/50`, `1/60`, and `1001/60000` seconds. It uses the reciprocal of `input.fallback_frame_rate` as the fallback period when VUI timing is absent or outside this set.

The default `audio_trim_unit_samples` value of 240 corresponds to 5 ms at 48 kHz. This default of 240 comes from observations with the pinned SDK and is not guaranteed by the vendor. streamflow passes the value unchanged to the LMS input module.

LMS input has no color fallback or override settings. The core's entrance conversion fills missing color information with legal, BT.709, and left.

```yaml
input:
  type: lms
  connection:
    id: "<LMS_ID>"
    password: "<LMS_PASSWORD>"
    channel: 1
  fallback_frame_rate: "30000/1001"
  decode_capacity_frames: 30
  audio_trim_unit_samples: 240
  receive_delay_ms: 120
```

LMS input rejects unknown settings before the first frame and reports their location.

#### NDI input

Select `--input-type ndi` or `input.type: ndi`. The standard distribution includes the NDI input module. Set `source_name` to the source name reported by the NDI sender, including any host prefix and spaces.

| Item | Type | Default | Meaning |
|---|---|---|---|
| `source_name` | Non-empty string without NUL | Required | NDI source to receive. Spaces and symbols are passed unchanged. |
| `receive_delay_ms` | Integer `0..2147483647` | `120` | Receive delay in ms, applied equally to video and audio by the NDI SDK. `0` disables the additional wait. |

Arguments override the file; when neither supplies `receive_delay_ms`, streamflow passes 120 ms. Fixed receive-side waits configured by input modules are excluded from the 100 ms latency target. Invalid names or delays stop startup before the first frame and identify the setting and value.

```yaml
input:
  type: ndi
  source_name: "camera (Studio A)"
  receive_delay_ms: 120
```

For example, receive NDI, process it with SPANv2, and send a different NDI source:

```bash
streamflow --input-type ndi --input-option "source_name='camera (Studio A)'" \
  --input-option receive_delay_ms=120 --inference-type spanv2 --inference-weights /path/to/spanv2-x2 \
  --output-type ndi --output-option source_name=streamflow --output-width 1920 --output-height 1080 --output-audio-enabled
```

NDI input does not provide motion vectors or residuals. It cannot be combined with CDA-VSR; streamflow reports the selected input and inference and exits with code `2` before processing the first frame. Use a compatible SPANv2 checkpoint for NDI input. The input receives frames in arrival order without frame sync; output cadence remains controlled by the output module.

SRT input is not supported by this version of streamflow. Selecting `input.type: srt` reports the unsupported input setting and exits before the first frame.

### `inference`

| Item | Type | Default | Meaning |
|---|---|---|---|
| `type` | String | Required | `cda-vsr` or `spanv2` (`type: spanv2` selects the SPANv2 module). |
| `weights` | String | Required | For both CDA-VSR and SPANv2, supply the path to a training export directory containing `weights.safetensors` and `manifest.json`. Relative paths are resolved from the configuration file's location. |
| `precision` | String | `fp16` | `fp16` or `fp32`. |
| `input_width` | Positive integer | Width of the first frame | Width of frames passed to inference. |
| `input_height` | Positive integer | Height of the first frame | Height of frames passed to inference. |

If both `input_width` and `input_height` are specified, streamflow opens the model before starting input reception, reducing the delay to the first output caused by frames accumulating immediately after startup.

streamflow rejects frames whose size differs from the inference input size determined at startup. Obtain the model checkpoint separately; the distribution files contain no weights or engines. The companion handles engine building and caching. CDA-VSR accepts producer-exported checkpoints trained with luma-range residuals and metadata `cda_vsr.residual_unit=luma-range`; checkpoints without this metadata are rejected at startup. Format conversion or manually adding metadata does not establish compatible training or replace the producer's export.

CDA-VSR and SPANv2 require a training export directory containing `weights.safetensors` and `manifest.json`. If `inference.weights` points to a single file, streamflow rejects the path when creating the model and exits with code `2`. If you set both `input_width` and `input_height`, streamflow rejects the file path before it starts receiving input. If you omit one or both dimensions, streamflow rejects the file path after receiving the first frame and before running inference.

`inference.weight_prefix` is not accepted for any model. See [ENGINE.md](ENGINE.md) for checkpoint preparation and for cache locations.

There is no operator command to exchange the input, output, or model in a running CLI process. Stop and restart streamflow to use a different selection or settings.

### `output`

The following items are common to outputs. Item names in the table are relative to output.

| Item | Type | Default | Meaning |
|---|---|---|---|
| `type` | String | Required | `lms` or `ndi`. |
| `width` | Positive integer | Required | Width of images placed in the post buffer. Images are resized if the inference result has a different size. |
| `height` | Positive integer | Required | Height of images placed in the post buffer. Images are resized if the inference result has a different size. |
| `delay_frames` | Positive integer | `2` | Playout delay N; storage capacity M must be at least N. |
| `prefill_frames` | Integer `1` for NDI and LMS | `1` | NDI and LMS require one initial frame for receipt scheduling. Other values stop startup before the first frame; choose the delay with `--output-delay-frames`. |
| `audio.enabled` | Boolean | `false` | Pass input audio together with the image only when `true`. |
| `audio.max_wait_ms` | Finite non-negative number | One output frame period, in ms | Maximum wait in milliseconds for a frame's audio immediately before output transmission, shared by NDI and LMS. The wait also ends earlier when the time left before the next frame is needed for sending, so late audio does not cause frames to be dropped. When the wait ends, missing audio is filled with silence. `0` sends immediately with silence for any missing audio. |

When neither arguments nor the configuration file supplies `output.audio.max_wait_ms`, streamflow passes one frame period in milliseconds, using the period with which the output opens: about 33.367 ms at 30000/1001 fps, 40 ms at 25 fps, or 16.683 ms at 60000/1001 fps. When the input period changes and the output reopens, the default follows the new period. An explicit value, including `0`, stays unchanged. Negative and non-numeric values stop startup before the first frame and identify the setting and value. Use `--output-option audio.max_wait_ms=0.125` to override the configuration file. Input reception and inference do not wait for audio; the output fills any missing audio with silence when the wait expires and sends the accepted frame.

For input carrying receipt times, NDI and LMS use the core's `receipt_schedule` mode. The core derives one playout schedule from input frame numbers, nominal frame periods and receipt observations, smoothing individual arrival jitter. `--output-delay-frames` or `output.delay_frames` selects delay N (default 2), with D = N × one input frame period added to that estimated progression. `--post-buffer-capacity-frames` or `pipeline.post_buffer_capacity_frames` selects waiting capacity M (default N + 3, minimum N). Capacity does not change the schedule, and the last image retained for repeats does not occupy these waiting slots. D stays fixed during a run and excludes encoding and transmission after selection; at 30000/1001 fps, N = 2 gives about 66.7 ms. FIFO and periodless exits do not receive N.

Thread P takes images in input order. If the output has already finished an image's own cycle without selecting it when thread P puts it in the post buffer, thread P may skip older images on its next read. It asks the output which cycle it can reach using the median processing time of up to five recent images, measured through the post buffer put. It processes the oldest waiting image expected to be ready in time, or the newest waiting image if none is expected to be ready. If it encounters a new schedule scope or an image marked with a discontinuity while skipping, it stops skipping and processes that image and the following images in input order. It discards earlier images predicted to miss their scheduled times together with their audio. If the queue is empty, the schedule is unavailable or the input is replaced, thread P resumes in input order.

For cycle j, the core selects the newest unsent image numbered j−2 through j in the same schedule. It keeps future images and discards older images and their audio. For example, in cycle 12 it prefers image 12, then 11, then 10. If none is available, the output repeats its last image with silence or waits if it has yet to send an image. It never fills elapsed cycles retrospectively.

Continuous input loses and repeats no images while capacity is sufficient, receipt jitter and processing finish within each image's schedule, and output work meets its period. Finishing processing within D after raw receipt alone does not establish that condition. Startup, input restart, persistent shifts in receipt times, numbering or cadence changes and overload recovery can cause drops, late selections and repeats. Normal correction applies to future cycles. The core alone estimates the schedule, independently of processing times and buffer occupancy. File inputs use backpressure to advance in order without receipt timestamps. File-to-file output writes each image once without waiting for a frame period.

streamflow creates and opens the output module after receiving the first frame, using that frame's `timing.input_number.frame_period`. When a later frame has a different period, streamflow waits for the previous output module to send its remaining frames, closes it, and opens a new output module and post buffer for the new period before forwarding that frame. Output is interrupted while the module is reopened. Frames with an unchanged period use the same output module; streamflow does not convert frame rates. `output.frame_rate` cannot be specified. For NDI and LMS, streamflow validates `output.prefill_frames=1` before receiving the first frame.

#### NDI output

For `type: ndi`, set the source name in `source_name`. It must be a non-empty string and defaults to `streamflow`. Spaces and symbols in the supplied string are not changed. NDI output does not accept `encoded_depth`; specifying it in YAML or with `--output-option encoded_depth=...` stops startup before the first frame and identifies `output.encoded_depth`.

```yaml
output:
  type: ndi
  source_name: streamflow
  width: 1920
  height: 1080
  prefill_frames: 1
  audio:
    enabled: false
```

#### LMS output

For `type: lms`, put `connection`, `video`, `encode`, `encoder`, and `conversion` settings in separate mappings. Put `width` and `height` directly under `output`.

LMS uses HEVC with NVENC and constant bitrate by default. For software HEVC encoding with FFmpeg, add both options to the command that selects LMS output.

```sh
--output-option encode.library=ffmpeg --output-option encoder.rate_control=abr
```

For HEVC, FFmpeg requires `abr`, an IDR interval equal to the GOP length, and `encoder.max_bitrate_bps=0`. The software HEVC encoder currently accepts 8-bit video with width and height divisible by 8. The LMS module reports incompatible rate control or GOP settings during output creation, before sending the first frame. The encoder checks the video format when the output opens.

LMS output always uses 0 for the acquisition timestamp passed to the SDK.

| Item | Type | Default | Meaning |
|---|---|---|---|
| `connection.id` | String | Required | LMS connection ID. Exactly 8 characters: three lowercase letters, a hyphen, and four lowercase letters (for example `abc-defg`). |
| `connection.password` | String | Required | LMS connection password. At most 8 ASCII characters; an empty value is allowed. |
| `connection.channel` | Integer `1..255` | Required | LMS channel. The channels a connection ID may use are set by that ID's LMS contract, and video and audio can allow different numbers of channels. For a video channel above the allowance, the LMS service accepts the connection and then reports `Channel has exceeded the allowed number!`; no video is delivered. |
| `video.bit_depth` | Integer | `8` | Output bit depth. |
| `video.colorspace` | String | `Rec.709` | Output colorspace. |
| `video.gamma` | String | `Rec.709` | Output gamma. |
| `video.matrix` | String | `BT.709` | Output matrix. |
| `video.siting` | String | `left` | Output chroma siting. |
| `video.range` | String | `legal` | Output range. |
| `encode.codec` | String `hevc` or `av1` | `hevc` | Codec of the sent video. The receiver must be set to the same codec. See [AV1 over LMS](#av1-over-lms). |
| `encode.library` | String | `nvenc` | `nvenc` for hardware encoding or `ffmpeg` for software encoding. |
| `encoder.bitrate_bps` | Integer | `10000000` | Target bitrate in bit/s. With `abr` this sets an average target without an upper bound. |
| `encoder.gop_frames` | Integer | `30` | GOP length in frames. |
| `encoder.idr_interval_frames` | Integer | Value of `gop_frames` | IDR period in frames. |
| `encoder.rate_control` | String | `cbr` | NVENC accepts `cbr` and `vbr`. FFmpeg accepts only `abr` for HEVC, which requires an explicit selection, and only `cbr` for AV1. |
| `encoder.max_bitrate_bps` | Integer | `0` | Use `0` for `cbr` and `abr`. For `vbr`, set a maximum in bit/s at least as high as `encoder.bitrate_bps`. |
| `conversion.allow_colorspace` | Boolean | `true` | Allow colorspace conversion in the output module. |
| `conversion.allow_gamma` | Boolean | `true` | Allow gamma conversion in the output module. |
| `conversion.allow_matrix` | Boolean | `true` | Allow matrix conversion in the output module. |

```yaml
output:
  type: lms
  connection:
    id: "<LMS_ID>"
    password: "<LMS_PASSWORD>"
    channel: 1
  width: 1920
  height: 1080
  prefill_frames: 1
  encode:
    library: ffmpeg
  encoder:
    rate_control: abr
    max_bitrate_bps: 0
  conversion:
    allow_colorspace: true
    allow_gamma: true
    allow_matrix: true
  audio:
    enabled: false
```

##### AV1 over LMS

LMS carries AV1 only between two endpoints that both use version 0.65.0 or later of the LMS module, such as two streamflow processes of version 0.16.0 or later. LMS does not tell the receiver which codec was sent, so set both ends to `av1` and use the same frame rate at both ends.

On the sending side, add this option to the command that selects LMS output:

```sh
--output-option encode.codec=av1
```

On the receiving side, add this option to the command that selects LMS input:

```sh
--input-option decode.codec=av1
```

- Sending with `encode.library=nvenc` needs a GPU with an AV1 encoder. `encode.library=ffmpeg` encodes AV1 on the CPU, accepts only `cbr`, and requires an IDR interval equal to the GOP length. It may not keep up with 1080p video; use NVENC when every image must be sent.
- Receiving works with either decode library, `decode.library=nvdec` (the default) or `decode.library=ffmpeg`. AV1 input provides no motion vectors or residuals, so it cannot be paired with CDA-VSR. Use a model such as SPANv2.
- After a gap in reception, no new image appears until the next key image. `encoder.idr_interval_frames` on the sender sets the longest wait.
- Set `input.fallback_frame_rate` to the frame rate of the sender when it is not `30000/1001`.

A combination that the library or the GPU cannot handle stops with the reason before the first image. streamflow does not switch to another codec or library.

The LMS module rejects unknown keys at creation and reports the offending key. Examples include `encoded_depth`, `id`, `bitrate_bps`, `video_range`, `work_queue_depth`, `encoder.vbv_buffer_bits`, `encoder.latency_profile`, and `buffering.work_queue_depth`.

#### SRT output

SRT output is not supported by this version of streamflow. Selecting `output.type: srt` reports the unsupported output setting and exits before the first frame.

### Additional modules and startup checks

The standard components are included in the native prefix. Additional components must be supplied as compatible native distributions placed in the same prefix layout; Python extras and wheels do not add modules to this application. A missing module, a module that cannot be loaded, and an incompatible module ABI produce distinct startup diagnostics. Read the selected component name, the core's reason, and any distribution name or installation guidance in the error. Missing selected components stop startup before the first frame.

streamflow checks the selected modules and the input/model combination during startup. A model that needs motion vectors and residuals requires an input that supplies them. Checkpoint or engine preparation errors stop startup with exit code `2`; the model may be prepared before reception when both input dimensions are supplied, or when the first frame arrives otherwise. Output checks that depend on the actual frame period happen when the output is opened for that frame. Correct the reported setting or component and start again.

#### Damaged video files

Reading video files requires the separately installed `pixtreme-transport-video` module. From version 0.25.0 of the module, the run stops with an error by default when the module detects a damaged video packet in the file. Earlier versions with the default `nvdec` decoder could read past the damage without reporting it. To continue to the end of the file instead, use version 0.25.0 or later and set:

```text
--input-option decode.allow_corrupted=true
```

In the configuration file, set `input.decode.allow_corrupted: true`.

When this setting is on:

- Images that may be affected by the damage are still processed and sent. The `corrupted` count in `progress` and `summary` shows how many such images were passed to inference. A count of 0 does not prove that the file is undamaged, because some losses cannot be detected.
- Images that cannot be recovered are left out together with their audio, so the output can be shorter than the original. Moving to the number of a missing image, or using it as the first or last image of the playback range, fails.
- Audio that cannot be recovered is left out until the module finds audio with a known time. If timestamps are missing or wrong, audio and video can be out of sync after the damage.
- Errors that decoding cannot continue from still stop the run. A file that yields no images also fails. With the `nvdec` decoder, if the rest of the file cannot be decoded after the damage, the input can report a normal end of file after the last image it could read. See [Shutdown and exit codes](#shutdown-and-exit-codes) for when the process exits.

### `diagnostics.stage_trace`

Recording is disabled unless a path is supplied. Use `--stage-trace-path trace.json` or the following optional configuration:

```yaml
diagnostics:
  stage_trace:
    path: trace.json
    capacity: 9000
```

`path` must be a non-empty string. A relative trace path starts at the process's current directory, including when written in a configuration file. The application opens and truncates the file at startup; its parent directory must exist and be writable. `capacity` must be a positive integer and defaults to `9000`, even when recording is disabled.

Recording retains recent timestamps in bounded input, processing, and output series, overwriting older records when capacity is reached. The processing series retains up to `capacity` recent frames; input and output series can overwrite earlier when there are repeated events within a frame. streamflow writes one JSON document to the trace file after cleanup, with the format name `streamflow.stage_trace`, version `1`, and `CLOCK_MONOTONIC` timestamps in nanoseconds.

When recording is enabled, NDI and LMS outputs, which select images by receipt time (`receipt_schedule`), also retain the core's playout schedule records, up to `capacity` records each time an output is opened. At that limit the core discards the oldest record and counts the loss. Before closing each output, streamflow takes its records and writes them to the same JSON document as the `exit_schedule` series: one entry per output open, with its `open_index`, the number of `discarded` records, and the records in decision order. Each record holds the image's coordinate and input number, a schedule scope identity, the scheduled time (`scheduled_at_ns`), the next input number's scheduled time (`valid_until_ns`), the decision time (`decided_at_ns`) in nanoseconds of the core's monotonic send clock, and the decision. A `SELECTED` image with `decided_at_ns >= valid_until_ns` was selected in a later cycle. `EXPIRED` means the output discarded the image without selecting it. Scope identities are numbered within the file (`scope_identity` is `file_local`) and do not identify scopes across runs. Outputs that do not select images by receipt time retain no schedule records. Standard output remains JSON lines. A second stop request can exit before the trace document is written. A trace write failure is reported on standard error and returns exit code `1`.

## Reading standard output

streamflow writes progress, operational events, and final statistics to standard output as one JSON object per line. No verbose option is needed. Argument and startup configuration errors are written to standard error with a description beginning with `streamflow:`.

| Item | Meaning |
|---|---|
| `kind` | `progress` for progress, `event` for operational events, and `summary` for final statistics. |
| `elapsed_s` | Seconds since the CLI began recording operational events, including connection and engine preparation time. |

### `progress` and `summary`

streamflow emits progress approximately every 0.05 seconds, including when no input is available or while waiting for modules or inference to start.

| Item | Records | Meaning |
|---|---|---|
| `received` | Both | Number of frames thread P took for processing. Excludes pre buffer overflow and images skipped before inference. |
| `processed` | Both | Number of images that completed inference, conversion, and the wait for GPU completion. |
| `sent` | Both | Sum of `inspection.sent_periods` across output modules, including modules closed after a period change. Includes send periods that repeat the last image; it is not a count of arrivals at the receiver. |
| `frame_selection` | Summary only | Frame selection mode reported by the last output (`receipt_schedule` for NDI/LMS). Null if no output was created. |
| `schedule_scope` | Summary only | Opaque scope identity hash for the last output's receipt grid; null before a grid is anchored. It is local to the process and is not a cross-run frame identifier. |
| `phase_correction_ms` | Summary only | Phase correction reported by the last output, in milliseconds; null if no output was created. |
| `receipt_error_ms` | Summary only | Last observed receipt time minus the grid's expected receipt time, including its phase before the current correction. The core retains this observation on repeats and clears it when a new grid is anchored. Null when unobserved. |
| `pre_dropped` | Both | Total number of images lost to pre buffer overflow or skipped before inference. |
| `pre_skipped` | Both | Subset of `pre_dropped` skipped to catch up after a missed cycle. Subtract this from `pre_dropped` to count pre buffer overflows. |
| `post_dropped` | Both | Total post buffer drops from overflow and images discarded during selection, summed across buffers replaced after period or output changes. |
| `post_expired` | Both | Subset of `post_dropped` discarded because the output chose a newer image or the image fell outside the selection range. The discarded images and their audio are not sent. |
| `dropped` | Both | Sum of `pre_dropped` and `post_dropped`. |
| `corrupted` | Both | Number of frames passed to inference with `corrupted` set to true. These frames may be affected by missing or damaged input data. A false or absent flag does not guarantee a correct image. Inputs that omit the flag leave the cumulative count unchanged. |
| `faulty_reference` | Both | Number of frames passed to inference with the missing-reference flag set to true. Explicit false and an absent flag are excluded. |
| `faulty_reference_unobserved` | Both | Number of frames passed to inference without an observed missing-reference flag. An absent flag is unknown, rather than a false observation. |
| `faulty_reference_processed` | Both | Number of frames with the missing-reference flag set to true that completed inference, conversion, and the wait for GPU completion, and were accepted by the post buffer. Excludes inference failures and post buffer acceptance failures. |
| `faulty_reference_processed_unobserved` | Both | Number of frames without an observed missing-reference flag that completed inference, conversion, and the wait for GPU completion, and were accepted by the post buffer. Excludes inference failures and post buffer acceptance failures. |
| `faulty_reference_post_dropped` | Both | Number of images dropped by the post buffer whose missing-reference flag was confirmed to have been true using the input number's scope and number recorded at insertion. |
| `faulty_reference_post_dropped_unobserved` | Both | Number of images dropped by the post buffer whose missing-reference flag was absent, or whose insertion record could not be matched (for example, because they had no input number). Explicit false does not increase this counter. |
| `send_fps` | Both | In progress records, the increase in `sent` over the preceding second; the count at the start of that second is linearly interpolated between observations. During the first second, the count since startup is used without extrapolation; zero before any sends are observed. In statistics, `sent / elapsed_s`. |
| `frame_ms` | Summary only | Thread P's frame processing time in milliseconds: `count`, `mean`, `median`, `p90`, and `maximum`. See below. |
| `age_ms` | `progress` | Milliseconds from the last processed frame's `next()` return to immediately before passing it to the post buffer. `"unobserved"` if not observed. |

`age_ms` retains the same value until the next frame is processed. It excludes time queued in the pre/post buffers and subsequent transmission; initialization or output opening performed while processing that frame can be included. It is not end-to-end latency.

`frame_ms` measures from just after thread P takes a frame from the pre buffer until the GPU completion wait returns. It includes processing and any initialization performed for that frame, and excludes pre/post buffer waits and transmission. Only frames that complete processing contribute. With no samples, `count` is `0` and the other fields are `null`. The median and p90 are estimates from a bounded histogram; the mean and maximum use the observed durations. These are elapsed durations, not GPU wait thread CPU time or end-to-end latency. This object does not appear in progress records.

A zero `faulty_reference` count means that no observed flag was true; it does not prove that every frame was examined. Read `faulty_reference_unobserved` alongside it. The processed and post-drop counters use the same distinction between true, false, and unobserved.

Post buffer insertion records retain only recent input numbers and missing-reference flags, bounded by the buffer depth. They do not retain image or side data arrays. The missing-reference counters exclude images dropped or skipped before inference. To check that frames with missing references progressed through processing, confirm `pre_dropped=0`, `faulty_reference>0`, and `faulty_reference=faulty_reference_processed`, and also read the post buffer counts for missing-reference drops and unobserved drops. Acceptance by the post buffer does not indicate arrival at an external receiver.

### `event`

| `event` value | Additional fields | Meaning |
|---|---|---|
| `config.duplicate_key` | `path` | Location of a duplicate key in the same YAML mapping. The later value is used, and a warning is emitted once before the first frame. |
| `startup.opening` | `role` | Starts opening the input (`entrance`) or output (`exit`) connection. |
| `startup.opened` | `role` | The input (`entrance`) or output (`exit`) connection's `open()` has returned successfully. Not emitted while retrying or when stopping. |
| `startup.waiting` | `role`, `error_type`, and `error_reason` if available | Waits after a recoverable failure during opening. |
| `input.colour` | `observed`, `defaults_used`, `resolved` | Records colors when an input snapshot is observed. The current core delivers the entrance snapshot with the first image, so this event normally accompanies the first image. During operation, colors are recorded again only when they change. |
| `input.first_frame` | `sequence`, `input_number` | Records the sequence and input number of the first image returned by `next()` once, before inference. Does not substitute the initial number from the open snapshot. |
| `input.frame_period` | `sequence`, `input_number`, `frame_period`, `initial_frame_period` | For the first image and images whose period changes, records the actual `timing.input_number.frame_period` and the initial period from the open snapshot as fraction strings. |
| `output.reopened` | `previous_frame_period`, `frame_period` | The output module finished sending frames for the previous period and was reopened for the new period. Both periods are fraction strings. |
| `input.interrupted` | `error_type`, `error_message`, and `error_reason` if available | `next()` returned a recoverable failure. Emitted once at the start of an interruption. |
| `input.reconnected` | None | Processing of the frame after an interruption has completed. |
| `exit.recoverable` | `error_type`, `error_message`, and `error_reason` if available | Reports a recoverable failure in the output module and continues with the same output. |
| `drop` | `sequence`, `input_number`, `reason` | The reason is `pre-buffer-full`, `pre-buffer-skipped`, `post-buffer-full`, or `post-buffer-expired`. Records without an input number use `null` for `input_number`. |
| `inference.reset` | `sequence`, `causes` | Resets CDA-VSR according to the input epoch, continuity scope, and source discontinuity flag. |
| `fatal` | `reason`, `error_type`, and `error_reason` if available | Reports a failure that prevents continuation once, then stops. |
| `stopping` | None | Starts cleanup in response to a stop request. |
| `stop.aborted` | None | A second or subsequent stop request aborted outstanding waits. |

CDA-VSR also resets for the first frame, the first frame after an interruption, and HEVC I frames (`codec=hevc`, `slice_type=2`). Frames with the missing-reference flag set to true are also passed to inference and sent to the output. Input timing and ancillary data are preserved in the output frame. With audio enabled, the frame retains its audio reference through inference; the output module resolves the audio immediately before transmission, subject to `output.audio.max_wait_ms`.

`input.colour.observed` contains `range`, `matrix`, `colorspace`, `gamma`, and `chroma_siting`, using the color names returned by the core and `null` for unobserved values. `defaults_used` contains the fields and values that were filled in; `resolved` contains all resolved color fields. If no fields were filled in, `defaults_used` is `{}`. If the snapshot itself has no color information, all three fields are `null`, distinguishing this case from one where no defaults were needed.

The following example shows records where the core supplies colors because no color values were observed, and the initial period at open differs from the actual image period. `elapsed_s` is omitted for this example.

```json
{"kind":"event","event":"input.colour","observed":{"range":null,"matrix":null,"colorspace":null,"gamma":null,"chroma_siting":null},"defaults_used":{"range":"legal","matrix":"BT.709","colorspace":"Rec.709","gamma":"Rec.709","chroma_siting":"left"},"resolved":{"range":"legal","matrix":"BT.709","colorspace":"Rec.709","gamma":"Rec.709","chroma_siting":"left"}}
{"kind":"event","event":"input.first_frame","sequence":241,"input_number":241}
{"kind":"event","event":"input.frame_period","sequence":241,"input_number":241,"frame_period":"1001/30000","initial_frame_period":"1/25"}
```

## Shutdown and exit codes

These exit codes apply to the pipeline process. See [operation keys and exit codes](#operation-keys-and-exit-codes) for the client.

When both input and output are video files or image sequences, streamflow completes the export after it writes the selected range for all requested passes and finalizes the output.

- If you omit both `--control-endpoint` and `control.endpoint`, the CLI then prints one `summary` and exits with code `0`.
- If you specify a control endpoint, the process stays running so you can select the next file. Check for `export_phase: "finished"` in the state returned by `streamflowctl --control-endpoint ENDPOINT status`. Stopping partway through a pass leaves that pass out of `completed_passes`.

When a file plays to a timed output such as NDI or LMS, the output keeps repeating the last image with silence at the end of playback.

To stop, press Ctrl+C once in the pipeline terminal, send SIGTERM on Linux, or use `streamflowctl --control-endpoint ENDPOINT stop` when local control is enabled. streamflow asks the input module to stop, waits for accepted inference and GPU work to finish, lets the output module finish processing the remaining post buffer contents, closes both modules, and finally emits `summary`.

A second or subsequent SIGINT or SIGTERM requests that streamflow abort outstanding waits for inference opening and execution, and input and output opening, join, and close. If waits are aborted, streamflow emits `stop.aborted` and `summary` and exits with code `1`. If no waits are aborted, normal shutdown behavior applies.

| Exit code | Meaning |
|---|---|
| `0` | Normal shutdown completed. Stopping a connection wait during startup or displaying `--help` also returns `0`. |
| `1` | A failure prevented continuation during operation or shutdown, or a second or subsequent stop request aborted completion waits. |
| `2` | Operation could not start because of a problem with arguments, the configuration file, a companion, a checkpoint, startup processing, or similar. The reason is written to standard error. |

When a startup error results in exit code `2`, streamflow does not emit `summary`. Read the item name and reason on standard error, correct the configuration or runtime environment, and start again.

Copyright © 2026 minamikik / sync.dev. All rights reserved.
