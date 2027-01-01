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

## Five poets

`poets.jsonl` has 539 poems for the classifier, from Wolne Lektury, downloaded on 2027-01-01 by `tadeusz/poets.py`. Each line has the poet, the work, the title, the address of the source and the text. The poems are in the public domain.

Left out: plays, translations, works that are mostly prose, second versions of the same poem, and *Beniowski*, because Bielik was tuned on it. Titles, footnotes, mottos and editors' remarks are left out too.

`load_passages` cuts the poems into passages of whole verses, 200 to about 640 characters long, with at most 40 from one work. A work is a cycle or a volume if the poem belongs to one. Each work is in one split only:

| Poet | Works | Training | Validation | Test |
|---|---|---|---|---|
| Mickiewicz | 37 | 307 | 66 | 66 |
| Słowacki | 69 | 381 | 82 | 81 |
| Syrokomla | 10 | 240 | 61 | 46 |
| Konopnicka | 24 | 203 | 44 | 43 |
| Tetmajer | 79 | 236 | 51 | 50 |

- No verse longer than 15 characters appears in more than one split.
- `é`, quotation marks, dashes and the first letter of a verse are written in one way for all poets. They differed between the editions and would give the answer away.
- Norwid and Asnyk were replaced by Syrokomla and Tetmajer before any training, because each had only 139 passages.
