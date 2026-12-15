# Timed construction trials

Each row links to one measured run. **Build** covers construction and export in seconds. **Total** adds calibration, loading, warm-up and reopening. GPU memory is the sampled peak in GiB. Points count settings in the requested domain. **Longest output** counts sampled tokens, including outputs that reached the configured cap.

A **singleton** row gives the single-sequence reference. A linked control indicates an [independently verified match](../benchmarks/verify_tree_pair.py) and the ratio divides reference time by trial time. **Different** means the computed trees disagreed. Those rows retain their times and omit the ratio. These checks compare runs of the map builder. Model answers are graded separately.

See [method and interpretation](throughput-extension.md), [trial exclusions](negative-results.md) and [canonical traversal receipts](data/compute/verified/). Run `python benchmarks/run_table.py --check` to validate this file.

## Nanbeige4.3-3B

| Workload | Run | Control or status | Points | Prefixes | Answers | Longest output | Build | Ratio | Total | Ratio | GPU GiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| box38 | [refbox38](data/compute/trials/refbox38.json) | singleton | 462,045,257,865,129,840 | 81,185 | 71 | 2,865 | 579.407 | — | 589.836 | — | 4.06 |
| box38 | [refbox38b](data/compute/trials/refbox38b.json) | singleton | 462,045,257,865,129,840 | 81,185 | 71 | 2,865 | 566.346 | — | 577.161 | — | 4.06 |
| box38 | [deferred38](data/compute/trials/deferred38.json) | [refbox38](data/compute/verified/deferred38.json) | 462,045,257,865,129,840 | 81,185 | 71 | 2,865 | 102.161 | 5.671× | 112.385 | 5.248× | 15.54 |
| box38 | [dense72](data/compute/trials/dense72.json) | [refbox38](data/compute/verified/dense72.json) | 462,045,257,865,129,840 | 81,185 | 71 | 2,865 | 89.643 | 6.464× | 100.485 | 5.870× | 14.41 |
| box38 | [dense72b](data/compute/trials/dense72b.json) | [refbox38](data/compute/verified/dense72b.json) | 462,045,257,865,129,840 | 81,185 | 71 | 2,865 | 90.565 | 6.398× | 101.512 | 5.810× | 14.41 |
| box38 | [fastbox38](data/compute/trials/fastbox38.json) | [refbox38](data/compute/verified/fastbox38.json) | 462,045,257,865,129,840 | 81,185 | 71 | 2,865 | 122.127 | 4.744× | 133.003 | 4.435× | 15.54 |
| he115 | [ref115a](data/compute/trials/ref115a.json) | singleton | 27 | 44,940 | 18 | 5,017 | 314.891 | — | 325.409 | — | 4.06 |
| he115 | [api115](data/compute/trials/api115.json) | [ref115a](data/compute/verified/api115.json) | 27 | 44,940 | 18 | 5,017 | 66.965 | 4.702× | 77.536 | 4.197× | 18.64 |
| he115 | [fast115b](data/compute/trials/fast115b.json) | [ref115a](data/compute/verified/fast115b.json) | 27 | 44,940 | 18 | 5,017 | 82.819 | 3.802× | 93.225 | 3.491× | 20.99 |
| he115 | [fast115c](data/compute/trials/fast115c.json) | [ref115a](data/compute/verified/fast115c.json) | 27 | 44,940 | 18 | 5,017 | 73.135 | 4.306× | 84.306 | 3.860× | 20.99 |
| he115 | [fast115d](data/compute/trials/fast115d.json) | [ref115a](data/compute/verified/fast115d.json) | 27 | 44,940 | 18 | 5,017 | 67.015 | 4.699× | 77.979 | 4.173× | 18.64 |
| he115 | [grow115](data/compute/trials/grow115.json) | [ref115a](data/compute/verified/grow115.json) | 27 | 44,940 | 18 | 5,017 | 129.546 | 2.431× | 140.392 | 2.318× | 8.13 |
| he115 | [grown115](data/compute/trials/grown115.json) | [ref115a](data/compute/verified/grown115.json) | 27 | 44,940 | 18 | 5,017 | 126.977 | 2.480× | 137.858 | 2.360× | 8.13 |
| he115 | [query115](data/compute/trials/query115.json) | [ref115a](data/compute/verified/query115.json) | 27 | 44,940 | 18 | 5,017 | 67.120 | 4.691× | 78.684 | 4.136× | 18.64 |
| he115 | [resize115](data/compute/trials/resize115.json) | [ref115a](data/compute/verified/resize115.json) | 27 | 44,940 | 18 | 5,017 | 72.999 | 4.314× | 84.183 | 3.865× | 8.13 |
| he4 | [refhe4](data/compute/trials/refhe4.json) | singleton | 28,659,590,127,469,298 | 9,634 | 9 | 2,541 | 65.825 | — | 76.280 | — | 4.06 |
| he4 | [fast4a](data/compute/trials/fast4a.json) | [refhe4](data/compute/verified/fast4a.json) | 28,659,590,127,469,298 | 9,634 | 9 | 2,541 | 27.017 | 2.436× | 37.375 | 2.041× | 10.64 |
| he76 | [ref76](data/compute/trials/ref76.json) | singleton | 28,659,590,127,469,298 | 50,127 | 12 | 11,198 | 384.420 | — | 395.127 | — | 4.06 |
| he76 | [fast76a](data/compute/trials/fast76a.json) | [ref76](data/compute/verified/fast76a.json) | 28,659,590,127,469,298 | 50,127 | 12 | 11,198 | 137.908 | 2.788× | 148.720 | 2.657× | 13.31 |
| ledger | [refledger](data/compute/trials/refledger.json) | singleton | 27 | 334,767 | 21 | 16,384 | 2801.767 | — | 2812.970 | — | 4.06 |
| ledger | [fastledger](data/compute/trials/fastledger.json) | [refledger](data/compute/verified/fastledger.json) | 27 | 334,767 | 21 | 16,384 | 631.758 | 4.435× | 643.035 | 4.375× | 21.23 |
| ledger | [optledger](data/compute/trials/optledger.json) | [refledger](data/compute/verified/optledger.json) | 27 | 334,767 | 21 | 16,384 | 525.333 | 5.333× | 535.914 | 5.249× | 21.23 |
| ledger2048 | [ref2048](data/compute/trials/ref2048.json) | singleton | 27 | 34,543 | 20 | 2,048 | 237.565 | — | 248.687 | — | 4.06 |
| ledger2048 | [speed2048](data/compute/trials/speed2048.json) | [ref2048](data/compute/verified/speed2048.json) | 27 | 34,543 | 20 | 2,048 | 40.161 | 5.915× | 50.428 | 4.932× | 5.73 |
| ledger4096 | [ref4096](data/compute/trials/ref4096.json) | singleton | 27 | 76,793 | 21 | 4,096 | 545.038 | — | 555.220 | — | 4.06 |
| ledger4096 | [ref4096b](data/compute/trials/ref4096b.json) | singleton | 27 | 76,793 | 21 | 4,096 | 547.542 | — | 558.252 | — | 4.06 |
| ledger4096 | [shared4096](data/compute/trials/shared4096.json) | [ref4096](data/compute/verified/shared4096.json) | 27 | 76,793 | 21 | 4,096 | 89.658 | 6.079× | 100.632 | 5.517× | 8.06 |
| ledger4096 | [speed4096](data/compute/trials/speed4096.json) | [ref4096](data/compute/verified/speed4096.json) | 27 | 76,793 | 21 | 4,096 | 95.657 | 5.698× | 106.309 | 5.223× | 8.06 |
| ledger4096 | [speed4096b](data/compute/trials/speed4096b.json) | [ref4096](data/compute/verified/speed4096b.json) | 27 | 76,793 | 21 | 4,096 | 95.726 | 5.694× | 106.683 | 5.204× | 8.06 |
| wide16 | [refwide](data/compute/trials/refwide.json) | singleton | 102,144,874,118,459,272,011,450 | 3,014 | 1,196 | 16 | 20.084 | — | 32.713 | — | 3.29 |
| wide16 | [fastwide16](data/compute/trials/fastwide16.json) | [refwide](data/compute/verified/fastwide16.json) | 102,144,874,118,459,272,011,450 | 3,014 | 1,196 | 16 | 11.227 | 1.789× | 23.370 | 1.400× | 3.34 |
| wide16 | [fastwide32](data/compute/trials/fastwide32.json) | [refwide](data/compute/verified/fastwide32.json) | 102,144,874,118,459,272,011,450 | 3,014 | 1,196 | 16 | 10.078 | 1.993× | 22.165 | 1.476× | 3.53 |
| window | [refwin](data/compute/trials/refwin.json) | singleton | 149,123,909,877,591,718 | 47,792 | 14 | 8,845 | 357.932 | — | 368.255 | — | 4.06 |
| window | [fastwinb](data/compute/trials/fastwinb.json) | [refwin](data/compute/verified/fastwinb.json) | 149,123,909,877,591,718 | 47,792 | 14 | 8,845 | 127.993 | 2.796× | 138.149 | 2.666× | 14.41 |

## Qwen4-35B-A3B

| Workload | Run | Control or status | Points | Prefixes | Answers | Longest output | Build | Ratio | Total | Ratio | GPU GiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| box76 | [refbox76](data/compute/trials/refbox76.json) | singleton | 462,045,257,865,129,840 | 17,404 | 13 | 3,705 | 210.053 | — | 244.460 | — | 19.40 |
| box76 | [fastbox76](data/compute/trials/fastbox76.json) | different | 462,045,257,865,129,840 | 18,726 | 16 | 3,323 | 38.594 | — | 67.103 | — | 20.95 |
| box76 | [fourbox76](data/compute/trials/fourbox76.json) | [refbox76](data/compute/verified/fourbox76.json) | 462,045,257,865,129,840 | 17,404 | 13 | 3,705 | 84.078 | 2.498× | 111.485 | 2.193× | 20.95 |
| box76 | [pickerboth](data/compute/trials/pickerboth.json) | [refbox76](data/compute/verified/pickerboth.json) | 462,045,257,865,129,840 | 17,404 | 13 | 3,705 | 40.465 | 5.191× | 69.140 | 3.536× | 20.95 |
| box76 | [pickervec](data/compute/trials/pickervec.json) | [refbox76](data/compute/verified/pickervec.json) | 462,045,257,865,129,840 | 17,404 | 13 | 3,705 | 39.410 | 5.330× | 68.708 | 3.558× | 20.95 |
| fan129 | [reffan129](data/compute/trials/reffan129.json) | singleton | 20 | 30,771 | 16 | 3,801 | 216.885 | — | 252.575 | — | 19.40 |
| fan129 | [fastfan129](data/compute/trials/fastfan129.json) | [reffan129](data/compute/verified/fastfan129.json) | 20 | 30,771 | 16 | 3,801 | 53.963 | 4.019× | 80.908 | 3.122× | 21.37 |
| fan76 | [reffan76](data/compute/trials/reffan76.json) | singleton | 20 | 18,011 | 14 | 3,105 | 139.473 | — | 174.071 | — | 19.40 |
| fan76 | [fastfan76](data/compute/trials/fastfan76.json) | [reffan76](data/compute/verified/fastfan76.json) | 20 | 18,011 | 14 | 3,105 | 36.244 | 3.848× | 65.232 | 2.668× | 21.37 |
| grid129 | [q4gridref](data/compute/trials/q4gridref.json) | singleton | 27 | 22,544 | 15 | 3,026 | 175.901 | — | 213.620 | — | 19.40 |
| grid129 | [all15q129](data/compute/trials/all15q129.json) | different | 27 | 21,734 | 14 | 2,428 | 40.547 | — | 68.778 | — | 21.26 |
| grid129 | [channelq129](data/compute/trials/channelq129.json) | [q4gridref](data/compute/verified/channelq129.json) | 27 | 22,544 | 15 | 3,026 | 80.994 | 2.172× | 107.854 | 1.981× | 21.26 |
| grid129 | [fusion15q129](data/compute/trials/fusion15q129.json) | [q4gridref](data/compute/verified/fusion15q129.json) | 27 | 22,544 | 15 | 3,026 | 41.951 | 4.193× | 70.033 | 3.050× | 21.26 |
| grid129 | [gridhost129](data/compute/trials/gridhost129.json) | [q4gridref](data/compute/verified/gridhost129.json) | 27 | 22,544 | 15 | 3,026 | 142.573 | 1.234× | 169.317 | 1.262× | 19.40 |
| grid129 | [pool15q129](data/compute/trials/pool15q129.json) | [q4gridref](data/compute/verified/pool15q129.json) | 27 | 22,544 | 15 | 3,026 | 84.938 | 2.071× | 112.304 | 1.902× | 21.26 |
| grid129 | [shaped129](data/compute/trials/shaped129.json) | [q4gridref](data/compute/verified/shaped129.json) | 27 | 22,544 | 15 | 3,026 | 40.803 | 4.311× | 69.139 | 3.090× | 21.26 |
| grid76 | [q4grid76](data/compute/trials/q4grid76.json) | singleton | 27 | 17,440 | 12 | 3,721 | 145.724 | — | 183.023 | — | 19.40 |
| grid76 | [pool12q76](data/compute/trials/pool12q76.json) | [q4grid76](data/compute/verified/pool12q76.json) | 27 | 17,440 | 12 | 3,721 | 60.496 | 2.409× | 87.768 | 2.085× | 20.95 |
| grid76 | [shaped76](data/compute/trials/shaped76.json) | [q4grid76](data/compute/verified/shaped76.json) | 27 | 17,440 | 12 | 3,721 | 38.801 | 3.756× | 66.454 | 2.754× | 20.95 |
| he154 | [refq154](data/compute/trials/refq154.json) | singleton | 28,659,590,127,469,298 | 32,942 | 7 | 14,891 | 401.008 | — | 438.276 | — | 19.40 |
| he154 | [faster6q154](data/compute/trials/faster6q154.json) | [refq154](data/compute/verified/faster6q154.json) | 28,659,590,127,469,298 | 32,942 | 7 | 14,891 | 118.531 | 3.383× | 147.119 | 2.979× | 21.04 |
| he154 | [rankq154](data/compute/trials/rankq154.json) | [refq154](data/compute/verified/rankq154.json) | 28,659,590,127,469,298 | 32,942 | 7 | 14,891 | 209.310 | 1.916× | 237.407 | 1.846× | 21.04 |
| he154 | [sixq154](data/compute/trials/sixq154.json) | [refq154](data/compute/verified/sixq154.json) | 28,659,590,127,469,298 | 32,942 | 7 | 14,891 | 122.361 | 3.277× | 149.149 | 2.939× | 21.04 |
| he154 | [slots6q154](data/compute/trials/slots6q154.json) | [refq154](data/compute/verified/slots6q154.json) | 28,659,590,127,469,298 | 32,942 | 7 | 14,891 | 219.859 | 1.824× | 255.732 | 1.714× | 21.04 |
| he76 | [refq76](data/compute/trials/refq76.json) | singleton | 28,659,590,127,469,298 | 4,102 | 3 | 2,351 | 44.383 | — | 81.145 | — | 19.40 |
| he76 | [fasterq76](data/compute/trials/fasterq76.json) | [refq76](data/compute/verified/fasterq76.json) | 28,659,590,127,469,298 | 4,102 | 3 | 2,351 | 26.947 | 1.647× | 63.455 | 1.279× | 19.84 |
| he76 | [hostq76](data/compute/trials/hostq76.json) | [refq76](data/compute/verified/hostq76.json) | 28,659,590,127,469,298 | 4,102 | 3 | 2,351 | 26.212 | 1.693× | 54.832 | 1.480× | 19.40 |
| he76 | [q76ranklive](data/compute/trials/q76ranklive.json) | [refq76](data/compute/verified/q76ranklive.json) | 28,659,590,127,469,298 | 4,102 | 3 | 2,351 | 25.980 | 1.708× | 54.618 | 1.486× | 19.84 |
| he76 | [triq76](data/compute/trials/triq76.json) | [refq76](data/compute/verified/triq76.json) | 28,659,590,127,469,298 | 4,102 | 3 | 2,351 | 17.571 | 2.526× | 44.055 | 1.842× | 20.09 |
