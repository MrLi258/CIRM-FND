# FineFake six-topic LODO data audit

Generated 2026-12-21T11:35:06.262076+08:00 on CPU with split seed 2021. Base commit `00790d479a57c30cb7bc9d3e390e6ea0979e349b`. Protocol `finefake_lodo_v1`.

Of 16,909 rows, 16,796 have named topics. Quarantine accounts for 349 rows (113 uncategorized, 48 with label conflicts and 188 cross-topic duplicates). Removing 1,277 redundant rows in 1,043 groups leaves **15,283 unique documents**.

Every raw label agrees with its fine-grained code after inversion. Raw 1 maps to real (0), raw 0 to fake (1). The six counts below follow codes 0 through 5. Fine labels, platform and image subsource are diagnostic metadata only.

Text preserves case after NFC, newline normalization and trimming. Groups use SHA-256 of NFKC case-folded text with whitespace collapsed. The lexicographically first ID survives. These checks cover exact normalized duplicates only.

## Partition checks

Each fold holds out the entire target. Each source topic and class contributes 20% to validation rounded to the nearest integer (minimum one). All pairwise sample ID and group ID intersections are empty. Target files were checked for data integrity and counts only.

| Target | Train | Val | Test | Real | Fake | Fake % |
|---|---:|---:|---:|---:|---:|---:|
| business | 11463 | 2864 | 956 | 454 | 502 | 52.51 |
| conflict | 10925 | 2730 | 1628 | 837 | 791 | 48.59 |
| entertainment | 9664 | 2414 | 3205 | 1492 | 1713 | 53.45 |
| health | 11679 | 2918 | 686 | 384 | 302 | 44.02 |
| politics | 8044 | 2009 | 5230 | 2658 | 2572 | 49.18 |
| society | 9365 | 2340 | 3578 | 1381 | 2197 | 61.40 |

### Fine-grained counts

| Target | Train (0–5) | Val (0–5) | Test (0–5) |
|---|---|---|---|
| business | 5402, 1135, 952, 2412, 1365, 197 | 1350, 264, 240, 599, 351, 60 | 454, 27, 69, 396, 4, 6 |
| conflict | 5095, 1082, 859, 2350, 1362, 177 | 1274, 243, 229, 585, 348, 51 | 837, 101, 173, 472, 10, 35 |
| entertainment | 4571, 830, 772, 2273, 1030, 188 | 1143, 195, 206, 549, 270, 51 | 1492, 401, 283, 585, 420, 24 |
| health | 5458, 1147, 947, 2552, 1366, 209 | 1364, 250, 257, 645, 352, 50 | 384, 29, 57, 210, 2, 4 |
| politics | 3639, 746, 590, 1783, 1186, 100 | 909, 168, 170, 423, 316, 23 | 2658, 512, 501, 1201, 218, 140 |
| society | 4660, 872, 854, 2295, 520, 164 | 1165, 198, 229, 569, 134, 45 | 1381, 356, 178, 543, 1066, 54 |

## Offline source tokenization

Verified FacebookAI/roberta-base at `e2da8e2f811d1448a5b465c236feacd80ffbac7b`. Each independent window holds up to 510 body tokens plus BOS and EOS. All body tokens were retained. Documents recur as sources across folds. No model training or target scoring took place.

| Target | Source | Body tokens | Mean | P95 | Max | Multi-window docs | Windows | Max windows/doc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| business | source_train | 3460668 | 301.9 | 1652 | 29039 | 1738 | 16336 | 57 |
| business | source_val | 921774 | 321.85 | 1670 | 29919 | 452 | 4197 | 59 |
| conflict | source_train | 3418448 | 312.9 | 1669 | 29919 | 1721 | 15807 | 59 |
| conflict | source_val | 826354 | 302.69 | 1679 | 13807 | 433 | 3881 | 28 |
| entertainment | source_train | 3138916 | 324.81 | 1693 | 25652 | 1563 | 14098 | 51 |
| entertainment | source_val | 866029 | 358.75 | 1753 | 29919 | 393 | 3691 | 59 |
| health | source_train | 3555344 | 304.42 | 1653 | 29919 | 1781 | 16709 | 59 |
| health | source_val | 940120 | 322.18 | 1684 | 25652 | 481 | 4263 | 51 |
| politics | source_train | 2082578 | 258.9 | 1516 | 24721 | 1103 | 10921 | 49 |
| politics | source_val | 586400 | 291.89 | 1605 | 24626 | 285 | 2854 | 49 |
| society | source_train | 3259484 | 348.05 | 1758 | 29919 | 1638 | 14076 | 59 |
| society | source_val | 837400 | 357.86 | 1781 | 24626 | 432 | 3547 | 49 |

### Source training lexicons

The Ġ prefix marks a leading space in RoBERTa subwords.

| Target | Selected | First ten subwords |
|---|---:|---|
| business | 200 | Battle, Ġvaccine, VID, ĠBiden, Ġvaccines, ĠDemocratic, Ġpresidential, ĠComment, Ġpolitical, WASHINGTON |
| conflict | 200 | Battle, Ġvaccine, ĠObama, Ġpresidential, ĠArrow, ĠBarack, VID, ĠGet, Ġcandidate, Share |
| entertainment | 200 | Battle, Ġvaccine, VID, Ġdisease, WASHINGTON, Ġvaccines, ĠObama, Ġpresidential, Ġphotograph, ĠDonald |
| health | 200 | Battle, ĠComment, Share, Advertisement, WASHINGTON, ĠAdd, ĠSave, ĠBiden, Ġsaved, ĠHillary |
| politics | 200 | Battle, VID, Ġvaccine, CNN, Ġvaccines, Ġphotograph, Ġdisease, irus, ĠâĢĵ, Share |
| society | 200 | Battle, Ġvaccine, ĠObama, ĠComment, Ġpresidential, VID, Ġviolence, Ġvoters, Share, Advertisement |

## SHA-256 verification

The [JSON audit](finefake_lodo_v1_audit.json) includes every split file, encoder asset, lexicon and source module hash. The data and weights remain local.

- FineFake.zip  `2aa25164cdcc39a765ae93ce15ebc22d0cef34ac257e06a92d8268be996652c4`
- FineFake.pkl  `d78cb3e83c9b52b8ab56674eef0ad77db9b6199018cb438d14004e5c2e654fd9`
- data_audit.json  `dd12bfdc9864cd81a9a5b1988395d80f454fe1fda8dfd3b569b9bccb84ec9940`
- dedup_report.jsonl  `75a6b01c4844f3562891ede3d337cf3dc6a47526b74ed52673b4a9ad0feacb34`
- dg_records.jsonl  `d8e7c86eb4fe654c779e2640534d4c48f2d759bfcc0fe102a1e96120b5b8ddd2`
- domain_label_counts.csv  `a998925fbe0aee172bb68386521e46938fe2258b9ed727481abe47ff90fbad5a`
- label_mapping.json  `bab562fd724ae89bd3aca7274e0db866ac53824fd3d5f8e7112da93e9c4191a8`
- quarantine.jsonl  `cd03ccf6d10639bfb54c29aa62192966a81909690d5de30e165717af60c21318`
- reference_records.jsonl  `e1a8caf1ebd659a47bbe84bc1156a7056b0c0ad6d95c02cf167ea28c910e3657`
- business/manifest.json  `e7d8e9e0f51618173f6cb4611e7cb1ce4e2744192b14a26db07d7aad7b3d0c17`
- conflict/manifest.json  `b8d888f9d85ff54c772ec6640bf319c59266507e8eb797cddbb077b209bbd0ff`
- entertainment/manifest.json  `d09b0105f7ef36c4bf56fc43e42dccffc323e18c27b0172b551ea2b2437d9755`
- health/manifest.json  `85618875016d6e6de2b75db4cd1ca31881f0c52001d4bec76eb1ddc0cf7aebaf`
- politics/manifest.json  `a467c39734acb966a6c4bbbea919d65ea1eb38815879ae6cb081fd14613c5cda`
- society/manifest.json  `464c5446932f51cf050d61fae614690982e36c0108de282f00c73d360d11100f`
