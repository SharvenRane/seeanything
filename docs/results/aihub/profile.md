| graph | variant | compute unit | latency ms (AI Hub estimate) | peak memory MB | layers per unit | job |
|---|---|---|---|---|---|---|
| owl_image | fp16 | gpu | 578.45 | 486.629376 | CPU 790 | jpyk661lg |
| owl_image | fp16 | npu | 24.41 | 303.931392 | NPU 790 | jgdyooxrg |
| owl_image | fp32 | cpu | 575.63 | 476.24192 | CPU 711 | j5qx336op |
| owl_image | int8dyn | cpu | 185.06 | 217.464832 | CPU 711 | jgo733zk5 |
| owl_image | w8a16 | npu | 8268.80 | 159.117312 | CPU 78, NPU 718 | jgdyooxzg |
| owl_image | w8a8 | npu | 9.69 | 351.440896 | NPU 715 | j5m133n95 |
| owl_text | fp16 | gpu | 7.15 | 335.958016 | CPU 742 | jp08llzn5 |
| owl_text | fp16 | npu | 1.26 | 228.016128 | NPU 742 | j5w0qqemp |
| owl_text | fp32 | cpu | 7.39 | 234.733568 | CPU 668 | jgl9334mg |
| owl_text | int8dyn | cpu | 1.78 | 146.948096 | CPU 668 | jpvyvvqrp |
| owl_text | w8a16 | npu | failed: The process ended because of a runtime error. Consult the runtime log for more d | | | j571xxy95 |
| owl_text | w8a8 | npu | failed: The process ended because of a runtime error. Consult the runtime log for more d | | | jgnd336qp |
| sam_decoder | fp16 | gpu | 24.20 | 152.068096 | CPU 411 | jgkw33eng |
| sam_decoder | fp16 | npu | 4.05 | 180.79744 | NPU 411 | jp1kee47g |
| sam_decoder | fp32 | cpu | 24.06 | 144.75264 | CPU 361 | jp3leennp |
| sam_decoder | int8dyn | cpu | 11.92 | 134.459392 | CPU 361 | jpe0kkovg |
| sam_decoder | w8a16 | npu | 618.68 | 177.21344 | CPU 397 | jpx8yykl5 |
| sam_decoder | w8a8 | npu | 1.78 | 171.114496 | NPU 370 | jp2qllkqp |
| sam_encoder | fp16 | gpu | 433.93 | 236.269568 | CPU 799, GPU 24 | jp8dzzqo5 |
| sam_encoder | fp16 | npu | 198.83 | 305.774592 | CPU 70, NPU 753 | jg97wwl85 |
| sam_encoder | fp32 | cpu | 544.97 | 303.681536 | CPU 754 | j569nn2y5 |
| sam_encoder | int8dyn | cpu | 292.17 | 377.151488 | CPU 754 | jgj6eedep |
| sam_encoder | w8a16 | npu | failed: Failed to profile the model: [tflite] Node number 814 (TfLiteQnnDelegate) failed | | | jp46vvl15 |
| sam_encoder | w8a8 | npu | 1072.12 | 198.774784 | CPU 70, NPU 684 | jprmeev7g |
