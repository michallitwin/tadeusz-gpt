# Data

Juliusz Słowacki, *Beniowski*, from Wolne Lektury, downloaded on 2026-12-29. The poem is in the public domain. The files are unchanged, with the original header and license footer.

| File | Cantos | Source |
|---|---|---|
| `beniowski_1_5.txt` | I to V | https://wolnelektury.pl/katalog/lektura/beniowski-piec-pierwszych-piesni/ |
| `beniowski_6_14.txt` | VI to XIV | https://wolnelektury.pl/katalog/lektura/beniowski-dalsze-piesni/ |

Both follow the edition by Bronisław Gubrynowicz, Lwów 1901.

## Splits

Whole cantos, made by `tadeusz/beniowski.py`:

| Split | Cantos | Characters | Share |
|---|---|---|---|
| Training | the other ten | 253,632 | 79% |
| Validation | IV, XIII | 33,323 | 10% |
| Test | V, XII | 34,327 | 11% |

No verse longer than 15 characters appears in more than one split.

## Cleaning

- Section numbers and the dotted lines that mark missing verses are removed.
- The vocabulary stays at the 87 characters of *Pan Tadeusz*. Of 321,269 characters, 420 were replaced with a known one, and 10 apostrophes were removed or merged into a quotation mark. Of the 420, 410 are quotation marks: `„` became `«` and `”` became `»`.
