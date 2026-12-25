# Can a deployed wildfire smoke detector run in 8 bits?

Pyronear's open smoke detector watches for the first plume of a wildfire from camera towers in France, Spain and Chile. It is a YOLO11s model that reads every camera frame at 1024 x 1024. This repository asks a deployment question about it: **if the model is quantized to 8 bits after training, to run faster and in less memory on small computers, does it miss fires that the 32-bit model catches?** The answer is measured on the same frames for every version of the model, so each change can be counted, not only the average score.

**Short answer:** the usual summary score barely moves, but at the alert threshold the 8-bit model misses smoke that the 32-bit model catches, small plumes most of all, and one fire service more than the others. Keeping the head's class scores and the first layer in 32 bits gives about half of it back for 7 ms more per frame. Quantizing every operation, as the toolkit does by default, makes the detector blind.

![Alarms on smoke and clear frames at the alert threshold, and plumes found by size](assets/int8_smoke.png)

| Model | AP50 | Smoke frames with an alarm | Frames lost / gained | Clear frames with an alarm | Small plumes found | Smoke sequences caught | Time per frame | File |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32-bit (deployed) | 0.735 | 84.5% | - | 3.4% | 63.1% | 121 of 126 | 317 ms | 38.2 MB |
| 8-bit, per-channel, ranges from all services | 0.705 | 76.0% | 103 / 20 | 3.4% | 50.0% | 118 of 126 | 117 ms | 10.3 MB |
| 8-bit, per-channel, ranges from Force 06 only | 0.710 | 74.0% | 115 / 12 | 2.7% | 47.8% | 118 of 126 | 120 ms | 10.3 MB |
| 8-bit, per-tensor (ONNX Runtime default) | 0.707 | 77.8% | 95 / 29 | 4.1% | 56.0% | 119 of 126 | 120 ms | 10.1 MB |
| 8-bit, class scores of the head in 32 bits | 0.700 | 79.8% | 73 / 27 | 4.1% | 54.4% | 119 of 126 | 128 ms | 10.7 MB |
| 8-bit, class scores and first layer in 32 bits | 0.719 | 80.1% | 64 / 21 | 3.4% | 55.7% | 121 of 126 | 124 ms | 10.7 MB |
| 8-bit, every operation (head included) | none | 0% | 829 / 0 | 0% | 0% | 0 of 126 | 104 ms | 10.1 MB |

All columns except AP50, time and size are at the engine's alert threshold of 0.35. Numbers: [`results/summary.json`](results/summary.json), [`results/extra.json`](results/extra.json), [`results/ap_paired_diff.json`](results/ap_paired_diff.json), [`results/sdis77_size_conf_or.json`](results/sdis77_size_conf_or.json).

1. **The summary score hides the change.** AP50 falls by 0.03 (0.735 to 0.705; paired bootstrap interval -0.051 to -0.013) and AP10 by 0.02. In exchange the 8-bit model is 2.7 times faster on this CPU and 3.7 times smaller.
2. **At the alert threshold it misses smoke that the 32-bit model catches.** It raises an alarm on 76.0% of the smoke frames instead of 84.5%: 103 frames lose their alarm and 20 gain one (McNemar p = 1e-14). False alarms on the 148 clear frames do not rise (3.4% for both). Of 126 smoke sequences, 4 that the 32-bit model catches are missed (1 is gained), and 10 are caught only on a later frame.
3. **The cause is lower confidence, and small plumes lose most.** Smoke boxes found by both models lose 0.067 in confidence on average: 0.088 for the smallest third of plumes and 0.052 for the largest. At 0.35 the 8-bit model finds 50.0% of the small plumes against 63.1%, but 79.0% of the large ones against 83.7%. Small plumes are often fires that have just started or are far away: the ones an early-warning camera is there for.
4. **A new threshold recovers part of it, at a price.** Lowering the 8-bit model's threshold to 0.235 brings back 85.1% of the smoke frames but doubles the false alarms (10 of 148 clear frames instead of 5). Set for the same 5 false alarms (0.30), it reaches 78.6%. The model calibrated on Force 06 alone does better here: at 0.22 it reaches 84.3% with the same 5 false alarms. All these thresholds were picked on the test frames themselves, so they are optimistic; a deployment must pick them on separate frames.
5. **One fire service pays more.** SDIS 77 (Seine-et-Marne) loses 30% of the boxes that the 32-bit model finds at 0.35, against 12% for SDIS 07 and 7% for Force 06. Its plumes are the smallest (73% of its boxes fall in the smallest third), but that is not all of it: compared at the same plume size and the same 32-bit confidence, its odds of losing a box are still 3.4 times higher (95% interval 1.8 to 6.7). Why is open.
6. **Where the calibration frames come from matters little here.** Ranges from Force 06 alone give 74.0% of smoke frames at 0.35, against 76.0% from all services. Per-tensor weights, ONNX Runtime's default, give 77.8% with slightly more false alarms (4.1%).
7. **Quantizing every operation makes the detector blind.** With the detection head in 8 bits too, the model finds nothing on any of the 1,129 frames. Its output tensor holds box coordinates in pixels (up to 1024) next to scores between 0 and 1, and a single 8-bit scale for both rounds every score to zero. Keeping the head's 24 decoding operations in 32 bits costs 13 ms per frame.

8. **Keeping a few layers in 32 bits gives about half of it back.** With the head's class-score branch (39 operations) and the first convolution (3 operations) left in 32 bits, the average confidence loss on smoke boxes falls from 0.067 to 0.026, and at 0.35 the model raises an alarm on 80.1% of the smoke frames instead of 76.0% (64 frames lost and 21 gained, against 103 and 20), finds 55.7% of the small plumes instead of 50.0%, and catches 121 of the 126 smoke sequences, as many as the 32-bit model, with false alarms unchanged (3.4%). It costs 7 ms per frame (124 against 117 ms, still 2.6 times faster than 32 bits) and 0.4 MB. A threshold of 0.285 then catches as many smoke frames as the 32-bit model (84.7%) with 5.4% of the clear frames alarmed, where the plain 8-bit model needs 0.235 and 6.8%. The class branch alone gives most of the gain (79.8%, but 4.1% false alarms).

**What this means for an 8-bit deployment:** the speed-up is real, but the alert threshold tuned for the 32-bit model is too high for the 8-bit one. Keep the head's class scores (and the first layer) in 32 bits, then re-pick the threshold on held-out frames, and check recall for small plumes and for each camera network, not only the average precision. The same pattern, a near-lossless average with missed fires underneath, is what [J2](https://github.com/Ashhar-Hussain/TinyMWAMNet) found for 8-bit wildfire image classifiers under distribution shift.

**Next:** quantization-aware fine-tuning; NCNN's 8-bit path on a Raspberry Pi, with the same layers kept in higher precision; and the engine's full alert logic on complete smoke sequences.

## What was compared

- **Model:** [pyronear/yolov11s](https://huggingface.co/pyronear/yolov11s), release v8.3.0 (Apache 2.0), the ONNX file that the Pyronear engine downloads. It is run exactly as the engine runs it: the same letterbox to 1024 x 1024, the same confidence filter and the same suppression of overlapping boxes (code copied from [pyro-engine](https://github.com/pyronear/pyro-engine), Apache 2.0; see [NOTICE](NOTICE)).
- **Images:** the validation split of [Pyro-SDIS](https://huggingface.co/datasets/pyronear/pyro-sdis) v2.0 (Apache 2.0): 1,129 frames from 84 cameras of 8 fire services and partners, with 1,099 smoke boxes drawn by Pyronear volunteers. 148 frames show no smoke: they are frames on which the deployed system raised a false alarm, so they test whether 8 bits raise more of them.
- **8-bit versions** (ONNX Runtime static quantization, QDQ format, 8-bit weights and activations, min-max ranges from 256 training frames that are never used for testing):
  - per-channel weights, ranges from frames of all fire services, with the detection head's decoding (box maths, sigmoid, final concatenation) kept in 32 bits;
  - the same, with ranges from one fire service only (Force 06, Alpes-Maritimes), to see whether frames from other services suffer;
  - per-tensor weights, ONNX Runtime's default;
  - every operation in 8 bits, the head included, as ONNX Runtime does when nothing is excluded.
- **Thresholds:** the engine keeps detections above 0.05 in each frame and raises an alert above 0.35 after combining several frames. Results are given per frame at both thresholds; the engine's combination over consecutive frames is not reproduced, because Pyro-SDIS keeps at most 10 frames of each smoke sequence.

## Measures

- **Smoke frames with an alarm** (any box above the threshold) and **clear frames with an alarm**, with McNemar's exact test on the frames where the 8-bit and 32-bit models disagree.
- **Smoke boxes found** (a detection above the threshold that overlaps the box with IoU of at least 0.1, since smoke has no sharp edge), split into thirds by box area: small plumes are the early ones that matter most.
- **Sequences caught:** frames from the same camera less than 30 minutes apart form one smoke sequence; a sequence is caught when any of its frames raises an alarm.
- **AP50 and AP10** (average precision at IoU 0.5 and 0.1) with 95% bootstrap intervals over frames.
- **Speed and size:** median time per frame on this CPU (2 cores, ONNX Runtime, 2 threads) and file size.

## Run it

```bash
pip install -r requirements.txt
./fetch.sh            # model and dataset from the Hugging Face Hub (about 1.4 GB)
./run_all.sh          # 8-bit versions, then every model on the validation frames; resumable
./run_fixes.sh        # the two versions with layers kept in 32 bits, then the analysis again
python smoke/plot.py results/summary.json assets/int8_smoke.png
```

On a 2-core CPU the whole run takes about two hours. `results/detections.jsonl` keeps every detection above 0.01 for every model and frame, so other thresholds can be studied without running the models again.

## Prior work

- Static 8-bit quantization of YOLO detectors is usually reported through mAP: for example, Karimov et al. ([arXiv:2508.19600](https://arxiv.org/abs/2508.19600), 2025) find 1.5 to 3.3 times speed-ups with TensorRT and a moderate mAP drop on clean images. Averages can hide large losses in single categories ([arXiv:2303.13003](https://arxiv.org/abs/2303.13003)), and Dutta et al. ([NeurIPS 2024](https://arxiv.org/abs/2407.09141)) showed for language models that answers can change while accuracy stays the same.
- This repository looks at a deployed system instead: the same frames before and after quantization, at the thresholds the engine uses, split by plume size and by fire service.

## Limitations

- One model and one quantization toolkit (ONNX Runtime on x86). The engine runs NCNN on Raspberry Pi computers; NCNN's own 8-bit tools may behave differently.
- The validation frames come from the same camera network as the model's training data, so this measures what 8 bits cost on known cameras, not under a new region.
- Frame-level results: the engine's alert logic, which combines consecutive frames, is not reproduced.
- ONNX Runtime 1.32's `CalibMaxIntermediateOutputs` option was not used: in that version it discards the collected ranges instead of merging them, so a calibration can end up using only its last frames.

## Related work in this profile

- [TinyMWAMNet](https://github.com/Ashhar-Hussain/TinyMWAMNet): 8-bit wildfire image classifiers for microcontrollers, lossless in-domain but missing fires under distribution shift (code for paper J2).
- [eurosat-edge-shift](https://github.com/Ashhar-Hussain/eurosat-edge-shift) and [ami-edge-shift](https://github.com/Ashhar-Hussain/ami-edge-shift): the same 8-bit question for satellite land cover and insect camera traps.
- [urdu-quant-fidelity](https://github.com/Ashhar-Hussain/urdu-quant-fidelity): what compression changes in language models, counted answer by answer.

## Licences

Code in this repository: MIT, except `smoke/pyro_utils.py` (Apache 2.0, Pyronear). The model and the dataset are Pyronear's (Apache 2.0) and are downloaded, not redistributed.
