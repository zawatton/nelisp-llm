# Hand reference cases: split size

Each row comes from the b13726 `split_str_to_n_bytes` behavior and was compared with the Lisp port.

| Input | b13726 result | Lisp result | Comparison |
| --- | --- | --- | --- |
| `0` | `0 bytes` | `0 bytes` | pass |
| `1` | `1 bytes` | `1 bytes` | pass |
| `32` | `32 bytes` | `32 bytes` | pass |
| `999` | `999 bytes` | `999 bytes` | pass |
| `1000` | `1000 bytes` | `1000 bytes` | pass |
| `1K` | `1000 bytes` | `1000 bytes` | pass |
| `2K` | `2000 bytes` | `2000 bytes` | pass |
| `0K` | `0 bytes` | `0 bytes` | pass |
| `3M` | `3000000 bytes` | `3000000 bytes` | pass |
| `10M` | `10000000 bytes` | `10000000 bytes` | pass |
| `1G` | `1000000000 bytes` | `1000000000 bytes` | pass |
| `0G` | `0 bytes` | `0 bytes` | pass |
| `1k` | `error: Invalid split size: 1k, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: 1k, must be a number, optionally followed by K, M, or G` | pass |
| `1m` | `error: Invalid split size: 1m, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: 1m, must be a number, optionally followed by K, M, or G` | pass |
| `1g` | `error: Invalid split size: 1g, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: 1g, must be a number, optionally followed by K, M, or G` | pass |
| `` | `error: Invalid split size: , must be a number, optionally followed by K, M, or G` | `error: Invalid split size: , must be a number, optionally followed by K, M, or G` | pass |
| `K` | `error: invalid literal for int() with base 10: ''` | `error: invalid literal for int() with base 10: ''` | pass |
| `M` | `error: invalid literal for int() with base 10: ''` | `error: invalid literal for int() with base 10: ''` | pass |
| `G` | `error: invalid literal for int() with base 10: ''` | `error: invalid literal for int() with base 10: ''` | pass |
| `-1` | `error: Invalid split size: -1, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: -1, must be a number, optionally followed by K, M, or G` | pass |
| `+1` | `error: Invalid split size: +1, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: +1, must be a number, optionally followed by K, M, or G` | pass |
| `1.0` | `error: Invalid split size: 1.0, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: 1.0, must be a number, optionally followed by K, M, or G` | pass |
| `1KB` | `error: Invalid split size: 1KB, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: 1KB, must be a number, optionally followed by K, M, or G` | pass |
| `1 K` | `1000 bytes` | `1000 bytes` | pass |
| `01` | `1 bytes` | `1 bytes` | pass |
| `0007` | `7 bytes` | `7 bytes` | pass |
| `999K` | `999000 bytes` | `999000 bytes` | pass |
| `1000K` | `1000000 bytes` | `1000000 bytes` | pass |
| `7M` | `7000000 bytes` | `7000000 bytes` | pass |
| `25M` | `25000000 bytes` | `25000000 bytes` | pass |
| `2G` | `2000000000 bytes` | `2000000000 bytes` | pass |
| `001G` | `1000000000 bytes` | `1000000000 bytes` | pass |
| `12kk` | `error: Invalid split size: 12kk, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: 12kk, must be a number, optionally followed by K, M, or G` | pass |
| `12MG` | `error: invalid literal for int() with base 10: '12M'` | `error: invalid literal for int() with base 10: '12M'` | pass |
| `12KM` | `error: invalid literal for int() with base 10: '12K'` | `error: invalid literal for int() with base 10: '12K'` | pass |
| `0.1G` | `error: invalid literal for int() with base 10: '0.1'` | `error: invalid literal for int() with base 10: '0.1'` | pass |
| `-2M` | `error: Invalid split size: -2M, must be positive` | `error: Invalid split size: -2M, must be positive` | pass |
| `+2M` | `2000000 bytes` | `2000000 bytes` | pass |
| ` 4` | `error: Invalid split size:  4, must be a number, optionally followed by K, M, or G` | `error: Invalid split size:  4, must be a number, optionally followed by K, M, or G` | pass |
| `4 ` | `error: Invalid split size: 4 , must be a number, optionally followed by K, M, or G` | `error: Invalid split size: 4 , must be a number, optionally followed by K, M, or G` | pass |
| `4
` | `error: Invalid split size: 4
, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: 4
, must be a number, optionally followed by K, M, or G` | pass |
| `0x10` | `error: Invalid split size: 0x10, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: 0x10, must be a number, optionally followed by K, M, or G` | pass |
| `1e3` | `error: Invalid split size: 1e3, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: 1e3, must be a number, optionally followed by K, M, or G` | pass |
| `K1` | `error: Invalid split size: K1, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: K1, must be a number, optionally followed by K, M, or G` | pass |
| `1T` | `error: Invalid split size: 1T, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: 1T, must be a number, optionally followed by K, M, or G` | pass |
| `1B` | `error: Invalid split size: 1B, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: 1B, must be a number, optionally followed by K, M, or G` | pass |
| `--` | `error: Invalid split size: --, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: --, must be a number, optionally followed by K, M, or G` | pass |
| `00K` | `0 bytes` | `0 bytes` | pass |
| `000M` | `0 bytes` | `0 bytes` | pass |
| `000G` | `0 bytes` | `0 bytes` | pass |
| `999999999` | `999999999 bytes` | `999999999 bytes` | pass |
| `999999999K` | `999999999000 bytes` | `999999999000 bytes` | pass |
| `1K2` | `error: Invalid split size: 1K2, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: 1K2, must be a number, optionally followed by K, M, or G` | pass |
| `1_M` | `error: invalid literal for int() with base 10: '1_'` | `error: invalid literal for int() with base 10: '1_'` | pass |
| `NaN` | `error: Invalid split size: NaN, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: NaN, must be a number, optionally followed by K, M, or G` | pass |
| `True` | `error: Invalid split size: True, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: True, must be a number, optionally followed by K, M, or G` | pass |
| `None` | `error: Invalid split size: None, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: None, must be a number, optionally followed by K, M, or G` | pass |
| `8T` | `error: Invalid split size: 8T, must be a number, optionally followed by K, M, or G` | `error: Invalid split size: 8T, must be a number, optionally followed by K, M, or G` | pass |
| `0M` | `0 bytes` | `0 bytes` | pass |
| `123G` | `123000000000 bytes` | `123000000000 bytes` | pass |
| `１２` | `12 bytes` | `12 bytes` | pass |
| `１２K` | `12000 bytes` | `12000 bytes` | pass |
| `١٢` | `12 bytes` | `12 bytes` | pass |
| `١٢K` | `12000 bytes` | `12000 bytes` | pass |
| `²` | `error: invalid literal for int() with base 10: '²'` | `error: invalid literal for int() with base 10: '²'` | pass |
| `²K` | `error: invalid literal for int() with base 10: '²'` | `error: invalid literal for int() with base 10: '²'` | pass |
| `Ⅻ` | `error: invalid literal for int() with base 10: 'Ⅻ'` | `error: invalid literal for int() with base 10: 'Ⅻ'` | pass |
| ` ٤K` | `4000 bytes` | `4000 bytes` | pass |
| `+٤_٠K` | `40000 bytes` | `40000 bytes` | pass |
| `4_2M` | `42000000 bytes` | `42000000 bytes` | pass |
| `_4G` | `error: invalid literal for int() with base 10: '_4'` | `error: invalid literal for int() with base 10: '_4'` | pass |
