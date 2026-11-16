# Actual CUDA training probes

{
  "python": "3.11.15 (main, Apr 14 2026, 14:31:26) [MSC v.1944 64 bit (AMD64)]",
  "platform": "Windows-10-10.0.26200-SP0",
  "torch": "2.7.1+cu128",
  "torch_cuda": "12.8",
  "cudnn": 90701,
  "ram_total_gib": 31.114261627197266,
  "disk_free_gib": 83.45682525634766,
  "driver": "610.88",
  "device": "cuda:0",
  "gpu": "NVIDIA GeForce RTX 5060 Ti",
  "capability": [
    12,
    0
  ],
  "arch_list": [
    "sm_50",
    "sm_60",
    "sm_61",
    "sm_70",
    "sm_75",
    "sm_80",
    "sm_86",
    "sm_90",
    "sm_100",
    "sm_120"
  ],
  "dedicated_vram_gib": 15.92828369140625,
  "bf16_supported": true,
  "probes": {
    "fp32": {
      "losses": [
        9.8861083984375,
        9.812821388244629
      ],
      "parameter_max_delta": 0.0020040571689605713,
      "passed": true,
      "grad_scaler_initial_scale": null
    },
    "bf16": {
      "losses": [
        8.64148998260498,
        9.617469787597656
      ],
      "parameter_max_delta": 0.002004072070121765,
      "passed": true,
      "grad_scaler_initial_scale": null
    },
    "fp16": {
      "losses": [
        10.397663116455078,
        8.467246055603027
      ],
      "parameter_max_delta": 0.0020042210817337036,
      "passed": true,
      "grad_scaler_initial_scale": 256
    }
  },
  "free_vram_gib": 14.748046875,
  "passed": true
}