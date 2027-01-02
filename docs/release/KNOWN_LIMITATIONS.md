# Known limitations

This guide covers the native C++ application in the distribution that contains this guide. The distribution's version is recorded as `version` in `share/streamflow/release.json`; [USAGE.md](USAGE.md) lists the file's location for each distribution. streamflow connects LMS or NDI input to compatible inference and LMS or NDI output through the C++ transport core. LMS supports CDA-VSR and SPANv2; NDI input supports SPANv2 and cannot supply the motion vectors and residuals required by CDA-VSR. Each process handles one stream on one GPU. See the [installation guide](INSTALL.md), [usage reference](USAGE.md), and [checkpoint requirements](ENGINE.md).

## Measured operation

Measurements apply only to the application version, checkpoint, and conditions stated with them. A measurement describes the distribution that contains this guide only when the stated version matches `version` in that distribution's `release.json`. None of these observations guarantees performance on other hardware or compatibility of another checkpoint. The performance, latency, and audio measurements in this guide ran under WSL2. For the native Windows distribution, this guide records only the v0.4.412 component creation and installer checks below; it contains no performance measurement on Windows.

### Native v0.4.412: two RTX A6000 GPUs under WSL2

The measurements used the v0.4.412 native application on a host with two NVIDIA RTX A6000 GPUs under WSL2, with exclusive use of both GPUs and all CPU cores. The pipeline and the sender used one GPU, the LMS receiver used the other GPU, and the NDI receiver ran on the CPU; the sender and receivers ran on the same host. Each run sent 9,000 frames through LMS input, CDA-VSR x2 fp16 from 960x540 to 1920x1080, and NDI or LMS output, with `input.receive_delay_ms: 0` and the default playout delay N = 2 and post buffer capacity M = 5. Each output had a rate run and a run that recorded diagnostic traces.

The checkpoint was `cda-vsr-x2-otf86-it100000.safetensors`. It is not the `cda-vsr-x2-ft_c6_p96_20261101_18k.safetensors` checkpoint distributed with v0.4.412, so these results do not describe performance with that checkpoint.

#### Processing and output rates

The output ratio is the observed output send rate divided by the nominal rate; it does not measure receiver arrival rate.

| Output | Thread P processing rate | Thread P frame processing time, median / p90 | Pre buffer / post buffer drops | Output send rate / nominal rate |
|---|---|---|---|---|
| NDI | 29.943 fps | 32.61 / 33.43 ms | 5 / 87 | 1.000025 |
| LMS | 29.947 fps | 32.89 / 33.93 ms | 276 / 79 | 1.000031 |

**Thread P did not reach 29.97 fps with either output.** The cause of the shortfall has not been established. These results do not establish uninterrupted processing at the nominal rate.

#### Sender-to-NDI-receiver latency

Over 135 samples, latency from the sender to the NDI receiver had a minimum of 79.1 ms, a median of 81.9 ms, a p90 of 83.5 ms, and a maximum of 87.9 ms. End-to-end latency for LMS output could not be obtained because the receiver's flashes could not be matched uniquely to the sender's flashes.

#### Audio observations

The tone counts were 135 of 135 in the NDI trace run, 132 of 135 with one short tone in the LMS rate run, and 130 of 135 in the LMS trace run. The cause of the LMS results has not been established, and those runs were not repeated.

#### Images discarded at their selection time

In the trace runs, the output's schedule records counted 142 images with NDI output and 173 images with LMS output that were discarded because their valid interval had expired. All of them occurred before the backlog created at startup had cleared; none occurred in the following approximately 8,500 frames. Thread P's processing of the first frame took 264 ms with NDI output and 9,456 ms with LMS output, and the backlog is read as the result of that long first-frame processing; see the LMS output startup limitation under [Operational limits and unverified scope](#operational-limits-and-unverified-scope).

### Native v0.4.412: distribution checks

- The v0.4.412 deb was installed in a new Ubuntu 24.04 container after registering the NVIDIA apt repository as described in [INSTALL.md](INSTALL.md), with one `apt install`. apt selected TensorRT runtime 11.5.0.63. `streamflow --help`, loading the standard components, and the configuration check passed. GPU operation was not part of this check.
- The components for LMS input, CDA-VSR or SPANv2, and NDI or LMS output, four combinations in all, were created from the Linux distribution with an NVIDIA RTX 4090 and from the prefix of the Windows zip with an NVIDIA RTX A6000. This guide records no pipeline run, performance, or latency measurement with the v0.4.412 Windows distribution.
- The v0.4.412 Windows installer was installed, installed again with the same version, and removed on a Windows host. Installation added the system PATH entry, the firewall rule, and the Installed apps registration; installing again did not duplicate them; removal removed them. When TensorRT 11 was not found, the installer stopped with exit code `1`, showing the DLL name and where to obtain it, and left nothing on the host. An automated test of the installer's graphical interface was not run.

### Native v0.4.398: RTX A6000 under WSL2

The measurements used the native shared-library prefix on one NVIDIA RTX A6000 under WSL2, with exclusive use of that GPU and all CPU cores. The sender and receivers ran on the same host; the sender and LMS receiver also used that GPU. Each run sent 9,000 frames at 30000/1001 fps through LMS input, CDA-VSR x2 fp16 from 960x540 to 1920x1080, and NDI or LMS output, with audio enabled.

#### Sender-to-NDI-receiver latency

Latency was measured from the sender handing a frame to LMS until the NDI receiver received it, excluding the 100 ms wait configured by `input.receive_delay_ms`. The three runs changed `output.audio.max_wait_ms` as follows:

| Audio wait limit | Samples | Minimum | Median | p90 | Maximum | First-half median | Second-half median |
|---|---|---|---|---|---|---|---|
| 0 ms | 135 | 47.1 ms | 48.5 ms | 50.0 ms | 59.9 ms | 48.0 ms | 49.4 ms |
| Default: one period, about 33.4 ms | 135 | 46.7 ms | 49.6 ms | 54.7 ms | 56.1 ms | 51.7 ms | 49.3 ms |
| 66.7 ms | 135 | 46.9 ms | 49.4 ms | 56.1 ms | 57.8 ms | 55.0 ms | 49.3 ms |

All 405 samples were below 100 ms under these same-host conditions. End-to-end latency for LMS output could not be obtained because the receiver's flashes could not be matched uniquely to the sender's flashes.

#### Audio observations

With all three wait limits, the NDI receiver recorded equal video and audio packet counts, audio packet sizes of 1601 or 1602 sample frames, and a median interval of 2002 ms between known tones, matching the source. At the LMS receiver, all audio packets except the last were complete, and no audio references were reported as unavailable.

The median interval from a received image flash to the corresponding tone onset was +6.5 ms for NDI and +13.0 ms for LMS for all three wait limits; positive values mean the audio followed the image. These observations cover the stated source and receivers. The actual time spent waiting for audio at the product's output, and the number of samples filled with silence there, are not available from standard output or the trace. When omitted, the audio wait limit is one frame period, determined each time the output opens. The table records the wait limits used in these historical measurements.

#### Processing and output rates

Separate rate measurements used `input.receive_delay_ms: 0` without diagnostic trace recording. The output ratio is the observed output send rate divided by the nominal 30000/1001 fps rate; it does not measure receiver arrival rate.

| Output | Thread P processing rate | Output send rate / nominal rate |
|---|---|---|
| NDI | 29.952 fps | 0.998730 |
| LMS | 29.808 fps | 1.002656 |

**Thread P did not reach 29.97 fps with either output.** These are single-run rate measurements; the cause of the shortfall has not been established. LMS-output runs in this measurement set dropped 540–554 frames in the pre buffer per run. These results do not establish uninterrupted processing at the nominal rate.

## Historical measurements

The following results describe versions earlier than v0.4.398 and their stated conditions. The Python-runtime results do not validate the native C++ application.

### Native v0.4.396: startup, output, and shutdown

On 2026-11-16, the v0.4.396 deb was installed with apt on WSL2 / Ubuntu 24.04 on a PC with one RTX 5090. The Windows batch files started LMS input through CDA-VSR x2 and SPANv2 x2 to NDI output, and both runs stopped with exit code `0`. These two runs shared the GPU and ran concurrently. This was a functional check of startup, output, and shutdown; performance, latency, and audio/video correspondence were not measured.

### Earlier Python runtime: RTX A6000 under WSL2

The following historical connection and performance measurements were made on an NVIDIA RTX A6000 under WSL2. The application versions for these runs are not recorded in this guide; they must not be read as results of any version of the native C++ application.

- LMS input, CDA-VSR x2 upscaling from 960x540 to 1920x1080, and NDI output ran with a Windows NDI receiver on the same PC. The receiver obtained 2,408 frames at 30000/1001 fps, with no backward or duplicate timecodes.
- For LMS input and LMS output, a separate receiver process received the same number of frames as the output module's sent periods, without gaps in received frame numbers.
- Eight synthetic H.265 streams with different properties, including B frames, absent VUI color information, absent VUI timing, IDR-only pictures, and CRA pictures, passed from LMS input to NDI output without stopping.
- The 2026-10-19 performance validation upscaled 960x540 to 1920x1080 with an x2 test checkpoint trained before the residual unit was changed to luma-range. Each run used 30,240 input frames (about 17 minutes). After consuming the startup backlog, thread P sustained 29.970 fps on this PC. These runs do not establish performance with a luma-range-trained checkpoint.

The performance runs recorded the following output counts and CPU time spent by the thread waiting for GPU completion. The CPU measurement uses `time.thread_time_ns`, in milliseconds per processed frame; it is not the elapsed duration of the wait or total process CPU utilization.

| Output | Output send periods | Received frames | GPU wait thread CPU time, median / p90 |
|---|---|---|---|
| NDI | 30,258 | 30,258 | 3.43 / 3.80 ms |
| LMS | 30,247 | 30,246 | 3.40 / 3.80 ms |

The cause of the one-frame difference between LMS send periods and received frames has not been established.

### Earlier Python runtime: RTX 5090 under WSL2 (Ubuntu 24.04)

Installation from an earlier Python-based archive was checked on an RTX 5090 (sm 120, 32 GB) under WSL2 with Ubuntu 24.04.5, glibc 2.39, and Windows NVIDIA driver 617.42. The application version of that installation check and the separate test checkout was not recorded in this guide. The engine preparation and short inference check below used **v0.4.169** with the CDA-VSR module version **0.10.2**, on 2026-10-23.

- After installing the required host build packages, the historical installation command installed streamflow and its runtime modules in a fresh CPython 3.12 environment. `streamflow --help` and imports of the LMS, NDI, and CDA-VSR modules passed. This validation did not include SPANv2. It is not an installation procedure for the native C++ application, which requires no Python environment.
- CuPy reported one visible CUDA device. In a separate repository checkout, 291 CPU tests and 78 GPU tests passed. The GPU tests required explicit `CUDA_VISIBLE_DEVICES=0`; leaving it unset skipped all 78 tests.
- With an empty TensorRT engine cache and default build settings, preparation of a CDA-VSR x2 fp16 engine for 960x540 input took about 19 seconds using the checkpoint supplied for v0.4.169. Sixty synthetic 960x540 inference frames then produced finite 1920x1080 output, with a median of 10.9 ms per frame.
- That historical check did not exercise real LMS input/output or NDI output on this GPU. The separate v0.4.396 functional check above does not turn these older engine timings into current performance results. The RTX A6000 results do not establish performance on the RTX 5090.

## Checkpoint requirements

The application packages contain no weights or engines. For CDA-VSR x2, verify the separate `cda-vsr-x2.tar.gz` against the Release's `SHA256SUMS`, extract it and set `inference.weights` to the extracted `cda-vsr-x2` directory. For SPANv2, obtain a compatible export separately from the producer. See [INSTALL.md](INSTALL.md). Running an inference module requires a supported checkpoint, a GPU, and TensorRT.

CDA-VSR accepts a training export directory with `weights.safetensors` and `manifest.json`. The checkpoint requires training with luma-range residuals and producer-exported safetensors metadata `cda_vsr.residual_unit=luma-range`. Checkpoints without this metadata are rejected at startup. Format conversion, extracting a weight set, or manually adding metadata does not establish compatible training or replace the producer's export.

The historical CDA-VSR x2 checkpoint associated with v0.4.165,
`cda-vsr-x2-otf79-it10000.safetensors`, had the following documented training scope. It is a different file from `cda-vsr-x2-ft_c6_p96_20261101_18k.safetensors`, distributed with v0.4.412. The following conditions and quality figures apply only to the v0.4.165 checkpoint.

- The weights are schedule-free averaged weights from iteration 10,000, during
  training. They are not a final model.
- Low-resolution training input was 8-bit 4:2:0 H.265 encoded with x265, GOP 10,
  no B frames, and one reference frame. Training did not include streams with
  B frames, more references, longer GOPs, or other bit depths and chroma formats.
- The training project's evaluation on four materials (560 frames) reported
  mean PSNR 29.612 dB and mean SSIM 0.7539. streamflow has not evaluated image
  quality with this checkpoint.

SPANv2 also requires a compatible training export directory containing `weights.safetensors` and `manifest.json`. Both models reject a single safetensors file path. Other network architectures, shapes, scales, and weights require validation by the corresponding inference module. See [ENGINE.md](ENGINE.md).

## Operational limits and unverified scope

- With live input and NDI or LMS output, a missed cycle can cause thread P to skip waiting images and their audio before inference. The estimate uses recent processing times. If processing suddenly speeds up, it can skip an image that would have been ready in time. If processing slows down, an image may still arrive late.
- The output can select an image up to two cycles after its scheduled cycle. At 30000/1001 fps with the default delay of two frames, this can put selection about 133.5 ms after the estimated input time, before encoding and transmission. When one image takes longer than about three input periods to process (about 100 ms at 30000/1001 fps), a growing share of results is too old to select, and new images are expected to stop at about four periods. The output then repeats the last image with silence or waits for a first usable image. A rising `sent` count alone does not confirm that the picture is changing.

  The table shows how often the output changed when processing was slowed down on purpose. The runs used a development build on an RTX 4090 under WSL2, with 960x540 LMS input at 30000/1001 fps, SPANv2 x2, NDI output and the default delay. Each row covers about 1,200 output cycles. Processing times between 1.72 and 3.24 periods were not measured.

  | Median processing time per image | Cycles with a new image | Longest time from receipt to selection |
  |---|---:|---:|
  | 13.0 ms (0.39 periods) | 100 % | 72.9 ms |
  | 36.5 ms (1.10 periods) | 90.9 % | 101.0 ms |
  | 57.3 ms (1.72 periods) | 59.2 % | 101.8 ms |
  | 108.2 ms (3.24 periods) | 22.0 % | 135.8 ms |

  On a Windows PC with an RTX PRO 4000 Blackwell, `streamflow.exe` with SPANv2 x2 and LMS output took 36.2 ms per image (1.09 periods) without any added delay. New images appeared in 91.4 % of the cycles, and the longest time from receipt to selection was 106.2 ms.

- While the audio of an LMS input is missing, the output sends silence and sender-to-receiver latency increases by about 25 ms. Both return to normal after the audio resumes. This was observed with a three-second interruption on Windows with SPANv2 x2 and NDI output.
- LMS supplies no media timestamp shared by images and audio, so the LMS input estimates which image each piece of audio belongs to, and a difference of some tens of milliseconds can remain. If images stop while audio continues, the audio of that gap is dropped. If audio alone arrives late and then catches up in a burst, some of it can be lost.
- Image quality has not been evaluated. The v0.4.412 and v0.4.398 latency and audio observations above cover only the stated same-host CDA-VSR x2 fp16 runs.
- With LMS output, sender-to-receiver latency can exceed 100 ms for I frames when the receiver's LMS SDK wait is 0 ms. At the default GOP length, one image in every 30 took longer to reach the receiver. The measurements used LMS input and CDA-VSR x2 on one host under WSL2 with two NVIDIA RTX A6000 GPUs and `input.receive_delay_ms: 0`, using development builds. In the runs of v0.12.3 and v0.12.4, the time from the return of streamflow's output send call to the return of the receiver's capture call had a median of about 31 ms for these images and about 8 ms for the others. The slower images are the IDR frames of the output stream, so their interval follows `output.encoder.gop_frames` (default 30). In a v0.12.5 run with `gop_frames: 31`, they occurred every 31 images. In three v0.12.5 runs, the difference averaged about 22 ms, of which about 19 ms lay between the return of the send call and the receiver's LMS SDK returning the image, and most of the rest was the receiver's decoding. The sending LMS SDK pauses briefly between groups of packets when it sends a keyframe. Halving the target bitrate from 10 to 5 Mbps did not reduce the delay, and a longer GOP makes the slower images less frequent without making them faster. Sender-to-receiver latency, measured from the sender's LMS SDK accepting a frame, was sampled at 135 flashes per run, all at one position within the 30-image interval. In the v0.12.4 run the flashes fell on the slower images. All 135 samples exceeded 100 ms, with a median of 113.3 ms and a maximum of 116.9 ms. In the v0.12.3 run they fell on other images, with a median of 88.5 ms and a maximum of 92.2 ms.

  A fixed wait in the receiver's LMS SDK smooths out the difference between I frames and other images. The 100 ms target excludes this wait and the input receive delay. Both still count toward elapsed time. In two v0.12.6 runs of about 60 seconds each, one per setting, median sender-to-receiver latency with a 0 ms receiver wait was 111.5 ms for I frames and 87.5 ms for other images. With a 120 ms receiver wait, the medians after subtracting that wait were 88.6 ms and 85.3 ms, respectively. All 45 I frames were below 100 ms after subtraction, but 5 of the 1,297 other images exceeded it. These runs shared CPU cores with other workloads.
- With LMS output, startup can lose the images that arrive during about the first 9 seconds. In the v0.4.412 LMS-output trace run, thread P's processing of the first frame took 9,456 ms, compared with 264 ms with NDI output. Input numbers 1 to 276 are absent from that run's records; they are read as dropped by the pre buffer while thread P waited. The wait is presumed to be the opening of the LMS output module, which streamflow performs after receiving the first frame; this cause has not been confirmed. In that run, images that reached the post buffer after their selection time were then discarded until the backlog cleared. Other hosts, receivers, network paths, models, and checkpoints require separate validation.
- On Windows, LMS output relies on fine process timers. While an LMS input or output is open, the bundled LMS module 0.76.0 raises the timer resolution of the streamflow process to 1 ms. Windows 11 does not guarantee this resolution while every window of the process is hidden or minimized. Without it, images that follow key images can be lost or damaged without an error. Keep the console window of `streamflow.exe` visible while it sends LMS output.
- With LMS output, the audio of about the first 2.5 seconds can occasionally fail to reach the receiver, without an error from streamflow. The video arrives from the start, and the later audio is continuous, but it stays about 10 to 15 ms earlier relative to the images than usual. This happened in 2 of 45 recorded runs to an LMS receiver on the same host, one with v0.17.5 and one with v0.17.6 before its release. In the run that recorded the audio times, streamflow passed the audio to the LMS SDK from the first image, and the receiver's LMS SDK began to return audio about 2.5 seconds later. The cause is unknown.
- With LMS output to a receiver on another network, about the first second of output video can fail to arrive after the output opens, without an error from streamflow. The LMS SDK begins delivering video several seconds after its sender starts, and the output waits 9 seconds before sending. In one of eight runs of the LMS module to a host on another network, delivery began about 10 seconds after the sender started. These runs tested the module with Linux SDK 20261023, not the streamflow application.
- When an LMS output is closed and opened again at once on the same channel, as streamflow does when the input frame period changes, the output can be interrupted for about 37 seconds. The LMS SDK can report the channel as in use for about 32 seconds after the close, and the bundled LMS module then waits another 4.5 seconds so that the receiver gets the first image. These times were measured with the LMS module, not with a complete streamflow run.
- streamflow is distributed for Linux x86_64 (Ubuntu 24.04 or later, including WSL2) as a deb and an archive, and for Windows x86_64 as a zip and an installer. The native Windows executable is in the Windows zip and installer. The Windows batch files in the Linux deb and archive start the Linux executable inside WSL2. The performance, latency, and audio measurements in this guide do not cover the native Windows executable, and the historical measurements have their own validation scopes.
- The Windows installer, uninstaller, and streamflow executables are not code signed. On Windows 11 with Smart App Control turned on, Windows blocks the installer, so streamflow cannot be installed. This was observed on one Windows 11 PC. Executables and DLLs taken from the zip are expected to be blocked as well, but this has not been checked. Smart App Control has no per-app exception. Using streamflow on such a PC requires turning Smart App Control off for the whole PC. A PC in evaluation mode can switch to on without user action.
- SRT input and output and SDI are not registered in this application. Selecting `input.type: srt` or `output.type: srt` reports that SRT is unsupported and exits before the first frame.
- The standard native prefix includes LMS, NDI, CDA-VSR and SPANv2 on Linux and Windows. On Linux, LMS requires glibc 2.39 or later, and NDI requires the host Avahi client library (`libavahi-client.so.3`). On Windows, the host supplies the Microsoft Visual C++ Redistributable (x64), and the folder containing the TensorRT DLL required by the distribution must be on PATH. TensorRT is supplied by the host on both platforms. Missing selected modules stop startup before the first frame with the component name and companion distribution.
- The core and output modules control send cadence, repetition of the last image with silence, audio sample count adjustment, and prefill waits. streamflow's `sent` statistic counts output send periods, including repeats; it does not establish arrival at a receiver.
- The CLI provides no operator command to exchange its input, output, inference model, or settings during operation. Stop and restart it to apply changes. Each process handles one stream; simultaneous connections to multiple inputs or outputs within a process are not supported.
- Output to files requires recent versions of the separately installed modules: `pixtreme-transport-video` 0.22.0 or later for video files, and `pixtreme-transport-sequence` 0.16.0 or later for numbered images. With earlier versions, output stops with an error, because the bundled pixtreme 3.16.1 rejects the CUDA streams that those versions use to convert or write images. If you added an earlier version to the installation, upgrade it before you update streamflow, or in the same step.
- With NDI input, images or audio can be lost around an interruption or an audio change. The [release notes](https://github.com/sync-dev-org/pixtreme-transport-ndi/releases/tag/v0.52.0) of the bundled NDI module 0.52.0 include two such cases:
  - If the sender reconnects within the receive delay (`input.receive_delay_ms`, default 120 ms), or the NDI SDK removes images without counting them as dropped, the module can mark a nearby image as the first one after the interruption and can move the starting point of the audio with it. streamflow plans its output anew from the marked image, so images received just before it can be missing from the output.
  - If the audio format changes or audio is lost partway through an image, that image can lose up to half a frame period of its audio.

  How often these cases occur has not been measured with streamflow.
- With video file input, the separately installed `pixtreme-transport-video` module can lose the audio of some images in versions up to 0.19.0 when the file stores more than one second of audio ahead of the images or after the last image. According to the module's release notes, version 0.20.0 fixes this.
- With video file input, `pixtreme-transport-video` versions up to 0.23.0 cannot read an MPEG-TS file (`.ts`) that stores several audio frames in one PES packet, which is how FFmpeg writes the format by default. Input stops with `The audio has no presentation timestamp`. According to the module's release notes, version 0.24.0 fixes this.
- Starting with version 0.20.0 of the `pixtreme-transport-video` module, a video input file that contains audio must be a regular file, because the module opens it twice. A path that supplies its data only once, such as a named pipe, fails before the first image. Do not replace the input file while it is in use. A video without audio can still be read from such a path.
- A second stop request can abort outstanding waits while work remains incomplete. Exit statistics describe observations, without guaranteeing completion or receiver delivery.
- Functional development tests use fakes at input/output SDK and inference engine boundaries. Those tests validate buffer ownership, settings, metadata, progress, and shutdown; they do not substitute for the real connection measurements above or evaluate real engine image quality.

Copyright © 2026 minamikik / sync.dev. All rights reserved.
