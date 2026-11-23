| graph | runtime | variant | size MB | p50 ms, 1 thr | p50 ms, 4 thr | p50 ms, 8 thr |
|---|---|---|---|---|---|---|
| owl_image | pytorch | fp32 |  | 841.4 | 324.9 | 250.6 |
| owl_image | onnxruntime | fp32 |  | 418.1 | 140.7 | 143.7 |
| owl_image | litert | fp32 | 358.2 | 425.3 | 126.7 | 113.1 |
| owl_image | litert | fp16 | 180.5 | 418.4 | 140.7 | 102.1 |
| owl_image | litert | int8dyn | 92.6 | 169.0 | 51.4 | 41.7 |
| owl_image | litert | w8a16 | 93.1 | 12952.2 | 12871.5 | 12301.9 |
| owl_image | litert | w8a8 | 92.3 | 759.3 | 682.1 | 645.4 |
| owl_text | pytorch | fp32 |  | 16.8 | 8.5 | 7.2 |
| owl_text | onnxruntime | fp32 |  | 10.0 | 4.1 | 4.1 |
| owl_text | litert | fp32 | 254.0 | 7.5 | 4.5 | 3.8 |
| owl_text | litert | fp16 | 127.4 | 7.9 | 4.0 | 3.6 |
| owl_text | litert | int8dyn | 65.3 | 2.0 | 1.1 | 1.2 |
| sam_encoder | pytorch | fp32 |  | 945.0 | 402.5 | 323.4 |
| sam_encoder | onnxruntime | fp32 |  | 483.4 | 215.4 | 204.5 |
| sam_encoder | litert | fp32 | 28.1 | 387.3 | 133.7 | 112.7 |
| sam_encoder | litert | fp16 | 16.8 | 386.6 | 134.4 | 112.7 |
| sam_encoder | litert | int8dyn | 11.3 | 308.6 | 154.6 | 128.1 |
| sam_encoder | litert | w8a16 | 9.3 | 9977.0 | 9950.7 | 9917.7 |
| sam_encoder | litert | w8a8 | 7.9 | 627.6 | 546.7 | 543.0 |
| sam_decoder | pytorch | fp32 |  | 69.8 | 35.7 | 22.2 |
| sam_decoder | onnxruntime | fp32 |  | 31.4 | 9.5 | 8.6 |
| sam_decoder | litert | fp32 | 24.8 | 25.1 | 7.6 | 5.6 |
| sam_decoder | litert | fp16 | 16.7 | 24.9 | 8.8 | 5.6 |
| sam_decoder | litert | int8dyn | 12.8 | 12.9 | 5.7 | 3.4 |
| sam_decoder | litert | w8a16 | 8.8 | 538.9 | 542.0 | 541.0 |
| sam_decoder | litert | w8a8 | 6.7 | 96.3 | 92.3 | 90.7 |
