# streamflow 操作マニュアル

この文書は、この文書を同梱した配布物の streamflow を説明します。配布物の version は `share/streamflow/release.json` の `version` に記録されます。各配布物での file の場所は [USAGE.md](USAGE.md) の表にあります。streamflow は C++ の application で、一つの process が GPU 一枚で一つの stream を扱います。配布物は、Linux x86_64 向けの deb と archive、Windows x86_64 向けの zip と EXE の installer の形で配られ、どれも LMS と NDI の入力と出力、CDA-VSR と SPANv2 の推論に使う標準の部品を持ちます。

## 導入

Linux で使う場合は、Ubuntu 24.04 以降の Linux x86_64 (WSL2 を含む) と、CUDA 13 に対応する NVIDIA の GPU 一枚と driver を用意します。WSL2 の driver は Windows の側に導入します。streamflow の実行に Python、uv、CUDA Toolkit は要りません。TensorRT は host の物を使います。

操作者は、提供者から deb またはアプリケーションの archive と、同じ Release の `SHA256SUMS` を受け取ります。[INSTALL.md](INSTALL.md) の第 1 章に従い、導入する配布物を `SHA256SUMS` と照合します。

続いて、[INSTALL.md](INSTALL.md) の第 2 章に従い、host の Ubuntu の version に合う NVIDIA の CUDA apt repository を登録します。Ubuntu 24.04 は `ubuntu2404`、Ubuntu 26.04 は `ubuntu2604` の repository を使います。WSL2 でも同じで、`wsl-ubuntu` の repository は TensorRT を持たないので使いません。その後、受け取った deb を次の一回の command で導入します。`X.Y.Z` は受け取った deb の file 名にある version に替えます。

```bash
sudo apt install ./streamflow_X.Y.Z_amd64.deb
streamflow --help
```

apt は TensorRT の runtime (`libnvinfer11`、11.2 以上)、NDI が使う Avahi の client の library などを入れます。既定では `avahi-daemon` も入れます。mDNS による NDI の発見を使う時は、送り手側の daemon を起動します。

実行 file は `/opt/streamflow/bin/streamflow` にあり、`/usr/bin/streamflow` から呼べます。archive を使う場合は [INSTALL.md](INSTALL.md) の第 3 章に従って展開し、`prefix/bin/streamflow` を直接呼びます。archive と deb は同じ native の prefix を持ちます。

Windows x86_64 で使う場合は、提供者から zip または EXE の installer と `SHA256SUMS` を受け取ります。NVIDIA の driver、TensorRT、Microsoft Visual C++ Redistributable (x64) を host に用意し、[INSTALL.md](INSTALL.md#native-windows) の第 9 章に従って照合と導入を行います。installer は、その PC の全 user に `C:\Program Files\streamflow` を既定の導入先として導入し、`bin` を system の PATH に足します。管理者の権限を持たない user は zip を展開し、`bin\streamflow.exe` を直接呼びます。

## 重みと設定

重みはアプリケーションの配布物に入りません。CDA-VSR ×2 を使う場合、操作者は同じ Release の `cda-vsr-x2.tar.gz` を別途取得し、`SHA256SUMS` と照合します。[INSTALL.md](INSTALL.md) の第 4 章 (Linux) または第 9 章 (Windows) に従って展開し、`inference.weights` に展開先の `cda-vsr-x2` ディレクトリを指定します。

SPANv2 の書き出しは提供者から別途受け取ります。提供者の手順で照合し、圧縮されていれば展開します。どちらの model でも、`weights.safetensors` と `manifest.json` を変更せずに同じディレクトリに保管し、そのディレクトリを指定します。互換性の条件は [ENGINE.md](ENGINE.md) にあります。

操作者は、書込み可能な作業 directory に設定 file と重みを置きます。[settings-example.yaml](settings-example.yaml) をコピーし、LMS の接続先と channel、password、重みの path、入出力の寸法を実際の値に替えます。重みの相対 path は設定 file の directory から解決します。詳しい設定は [USAGE.md](USAGE.md) を参照します。

音声を出力する時は、操作者が `--output-audio-enabled` または `output.audio.enabled: true` を指定します。`--output-audio-enabled` は値なしで true を表し、`--output-audio-enabled=true` とも書けます。設定 file で音声を有効にしていても、`streamflow --config settings.yaml --output-audio-enabled=false` で無効にできます。`=` の後ろの値は YAML の bool として読み、`off` や `TRUE` も使えます。bool でない値 (`1`、`null`、空の値など) は、streamflow が設定の key を示して終了 code 2 で拒みます。`--output-audio-enabled false` のように値を次の引数へ分ける書き方は受け付けません。

入力と推論は音声の到着を待たず、出力 module が送信の直前に画に対応する音声を確定します。音声を待つ時間の上限は `output.audio.max_wait_ms` で指定します。省略すると、streamflow は出力を開く時の frame 周期一つ分を ms で渡します (30000/1001 fps なら約 33.367 ms、25 fps なら 40 ms)。入力の周期が変わり出力を開き直す時は、新しい周期に合わせます。明示した値は周期が変わっても保ちます。0 は待たずに送る指定で、上限の前でも、次の画を選ぶまでに送り終える時間が要る所で待ちを終えます。待ちを終えるまでに届かなかった音声は無音で埋めます。操作者は 0 以上の有限の数を指定します。負の数や数でない値を指定すると、streamflow は最初の frame の前に止まります。

NDI と LMS の出力へ受取の時刻を持つ入力を送る時、core は入力の番号と公称周期、受取の観測から、揺れを均した一つの再生の予定を作ります。操作者は `--output-delay-frames N` または `output.delay_frames: N` で、その予定に加える遅延 D = N × 一周期を選びます。既定は N = 2 です。保管の枚数 M は `--post-buffer-capacity-frames M` または `pipeline.post_buffer_capacity_frames: M` で選び、省略時は N に 3 を足した値になります。M は N 以上で、最後に送った画を含まない待機中の画の容量です。M を増やしても D は変わりません。M < N の時、streamflow は二つの項目と値を示して最初の frame の前に止まります。

thread P は通常、入力順に画を処理します。処理した画を post buffer に入れた時点で、出口がその画を選ばずにその周期の選択を終えていた場合だけ、次の取り出しで古い画を間引くことがあります。直近の最大 5 枚の処理時間の中央値を使い、待っている画の中で予定に間に合う見込みの最も古い一枚を処理します。どれも間に合わない見込みなら最新の一枚を処理します。間引く途中で予定の範囲が変わるか、不連続の知らせを持つ画に当たると、そこで間引きを止め、その画から入力順に処理します。変わり目より前の、間に合わない見込みの画は音声と一緒に捨てます。待っている画がない時や、出口が予定を答えられない時は、入力順に取ります。

出口は今の周期とその前の二周期に当たる未送信の画から、最も新しい一枚を選びます。例えば 12 番の周期なら 12、11、10 番の順に候補を探します。未来の画は残します。間引いた画や出口で外した画の音声も一緒に捨てます。進捗と終了統計の `pre_skipped` は推論前に間引いた枚数です。pre buffer の満杯で失った枚数は `pre_dropped` から `pre_skipped` を引くと分かります。

入力が連続し、容量が足り、各画が受信の揺れと処理を含めて自分の予定に間に合い、出力の処理も周期に間に合う間は、出力は画を捨てず、前の画を繰り返しません。送る画が無い周期は、出力が最後の画と無音を送ります。まだ一枚も送っていない時は最初の候補を待ちます。過ぎた周期は後から埋め直しません。起動、入力の再開、受取の持続する段差、番号の範囲や周期の変更、過負荷からの復帰では、core は今の入力の進行に合う予定から続けます。移行中は画の欠落や繰り返し、予定より後の周期での選択が起こりえます。core は処理の時間や buffer の占有量で D を増やさず、通常の補正を次以降の予定へ適用します。D は画を選ぶ予定までの遅延で、その後の encode と送信の時間を含みません。file 入力は受取の時刻を作らず、入力の順に送ります。入出力がともに file の時は周期を待たず各画を一度だけ書きます。

`output.prefill_frames` は NDI と LMS では 1 のみを受け付けます。不正な値を指定すると、streamflow は最初の frame の前に理由と `--output-delay-frames` を案内して止まります。

960×540 の入力を CDA-VSR ×2 で 1920×1080 にして NDI に送る例は次の形です。

```yaml
input:
  type: lms
  connection:
    id: "<LMS_ID>"
    password: "<LMS_PASSWORD>"
    channel: 1
inference:
  type: cda-vsr
  weights: models/cda-vsr-x2
  input_width: 960
  input_height: 540
output:
  type: ndi
  width: 1920
  height: 1080
```

## LMS の入力の decode

操作者は `--input-option decode.library=nvdec` または設定 file の `input.decode.library: nvdec` で LMS の入力の decoder を選びます。値は文字列 `nvdec` と `ffmpeg` で、省略時は `nvdec` です。`ffmpeg` は受け取った access unit を受信の thread で software の decode します。`ffmpeg` では `input.decode_capacity_frames` は decode の前の queue の深さだけに効き、decoder の surface の数には当たりません。

`ffmpeg` は motion vector と残差を出せないため、CDA-VSR と組むと streamflow は理由を示して最初の frame の前に止まります。操作者は SPANv2 など motion vector と残差を要らない model を選びます。入力 module は走行中に decoder の library を切り替えません。操作者は設定を変える時に停止してから起動し直します。

## NDI の入力

操作者は `--input-type ndi` または設定 file の `input.type: ndi` で NDI の入力を選び、`source_name` に送り手が示す NDI の source の名前を指定します。名前は必須で、空文字と NUL を含む文字列は使えません。host の接頭辞、空白、記号を含め、実際の source 名をそのまま指定します。

操作者は `receive_delay_ms` に 0 から 2147483647 までの整数を ms 単位で指定できます。引数にも設定 file にも無い時は、streamflow が 120 ms を渡します。NDI SDK は映像と音声に同じ受信 delay を適用し、0 は追加の待ちを無くす指定です。入力 module の受信の側の待ちは、100 ms の遅延の目標に数えません。不正な名前や delay を指定すると、streamflow は項目と値を示し、最初の frame の前に終了 code 2 で止まります。

NDI の入力は motion vector と残差を出さないため、CDA-VSR と組めません。この組み合わせでは、streamflow が入力と推論の名前を示して最初の frame の処理前に止まります。操作者は SPANv2 と、それに対応する学習の書き出しの directory を選びます。

```yaml
input:
  type: ndi
  source_name: "camera (Studio A)"
  receive_delay_ms: 120
inference:
  type: spanv2
  weights: models/spanv2-x2
output:
  type: ndi
  source_name: streamflow
  width: 1920
  height: 1080
```

同じ構成を引数だけで指定する例は次の形です。操作者は source 名と重みの path を実際の値に替えます。

```bash
streamflow --input-type ndi --input-option "source_name='camera (Studio A)'" \
  --input-option receive_delay_ms=120 --inference-type spanv2 --inference-weights models/spanv2-x2 \
  --output-type ndi --output-option source_name=streamflow --output-width 1920 --output-height 1080
```

操作者が設定 file と引数の両方に同じ項目を指定した時は、streamflow が引数の値を使います。NDI の入力は届いた画を順に受け、frame sync を使いません。出力の周期の調整は、LMS の入力と同じく出力 module が行います。

## 起動と停止

deb から導入した場合、操作者は自分の作業 directory で次を実行します。root では実行しません。

```bash
streamflow --config settings.yaml
```

archive の場合は、展開した directory から `./prefix/bin/streamflow --config settings.yaml` を実行します。Windows の installer で導入した場合は、新しい terminal を開いて同じ `streamflow --config settings.yaml` を実行します。Windows の zip の場合は、`streamflow` を展開した folder の `bin\streamflow.exe` の絶対 path に替えて実行します。初回は重み、入力寸法、GPU に応じた TensorRT の engine を準備するため時間が掛かります。GPU をほかの作業が使っている間に準備した engine は遅くなることがあり、保存されて使われ続けます。初回と、engine を作り直す更新の直後は、GPU が空いている時に起動します。作り直す方法は [ENGINE.md](ENGINE.md#engine-preparation-and-cache) にあります。Python の環境を作る必要はありません。

操作者は設定 file を省いて、[USAGE.md](USAGE.md#startup-arguments) の引数だけでも起動できます。`--config` と引数を併せて渡す時は、引数の値を使います。`--inference-weights` の相対 path は起動時の作業 directory、設定 file の `inference.weights` の相対 path は設定 file の directory から読みます。

Windows から WSL2 の中の Linux の streamflow を起動する時は、deb の `/opt/streamflow/share/streamflow/windows/` または archive の `prefix/share/streamflow/windows/` にある `streamflow-cdavsr.bat` か `streamflow-spanv2.bat` を Windows にコピーして使います。操作者は先頭の `WSL_DISTRO`、`STREAMFLOW_MODEL` (WSL の中の CDA-VSR または SPANv2 の学習の書き出しの directory の絶対 path)、`NDI_NAME` を変え、`streamflow-cdavsr.bat abc-defg 1 120` の形で LMS の ID、channel、receive_delay_ms を渡します。未指定の値は入力を求められ、receive_delay_ms の空欄は 120 ms になります。batch file は LMS → 選んだ model の ×2 → 1920×1080 の NDI と音声の引数を組み立て、WSL の `streamflow` を直接起動します。配置と準備は [INSTALL.md](INSTALL.md#windows-batch-files-for-wsl) にあります。

streamflow は、一行に一つの JSON で進捗、出来事、最後の統計を標準出力に出します。進捗は入力や engine の準備を待つ間も約 0.05 秒ごとに出ます。`sent` は出力 module の送信周期の数で、最後の画の繰り返しも数え、受信側への到達を表しません。最後の `summary` には thread P の処理時間 `frame_ms` (件数、平均、中央値、p90、最大、単位 ms) が出ます。この処理時間は、推論と変換、GPU の完了待ちを含み、送受信を通した遅延ではありません。統計の各項目は [USAGE.md](USAGE.md#reading-standard-output) を参照します。

起動時の問題は標準エラーに出します。部品が無い時は最初の frame の前に止まり、部品の名前と、core が返す配布名または prefix へ部品を足す案内を示します。部品が無い場合、読込みに失敗した場合、ABI が合わない場合を区別します。

入力と出力がどちらも動画の file または連番の画像の時、streamflow は選んだ範囲を指定した回数だけ書き出し、出力 file を仕上げます。

- 操作者が引数の `--control-endpoint` と設定 file の `control.endpoint` を両方とも省いた時は、書き出しが完成すると CLI が `summary` を一度出して終了 code 0 で終わります。
- 操作者が接続口を指定した時は、書き出しが完成した後も、次の file を選べるように process が残ります。操作者は `streamflowctl --control-endpoint ENDPOINT status` で `export_phase` が `finished` になったことを確かめます。途中で止まった周回は `completed_passes` に入りません。

動画の file や連番の画像を NDI や LMS など周期のある出力へ送る時は、再生の終わりに最後の画と無音を送り続けます。

停止する時は Ctrl+C を一回押すか、SIGTERM を一回送り、受け付けた処理と入出力の終了を待ちます。接続口を指定した時は、別の terminal から `streamflowctl --control-endpoint ENDPOINT stop` でも停止を要求できます。待っている間の二回目以降の SIGINT または SIGTERM は残りの待ちを打ち切り、`stop.aborted` と統計を出して終了 code 1 で終わります。打ち切る待ちが無い場合は通常の停止になります。接続口を指定せずに起動した運転で入力、出力、model を変える時は、停止してから設定を変えて起動し直します。

| 終了 code | 意味 |
|---|---|
| 0 | 書き出しの完成による終了、通常の停止、起動時の接続待ちの停止、または `--help` |
| 1 | 運転中の異常、または停止の待ちの打切り |
| 2 | 引数、設定、部品、重みなどによる起動の失敗 |

起動の失敗で終了 code 2 になった場合、`summary` は出ません。操作者は標準エラーの項目と理由を読み、設定や実行環境を直して起動し直します。既知の制限と各 version の性能・遅延の計測条件は [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) を参照します。

Copyright © 2026 minamikik / sync.dev. All rights reserved.
