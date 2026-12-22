# Single precomputed Uccle temperature input

The research runners read `Uccle_summaries.csv` directly. No daily record or
aggregation script is needed. The CSV contains the following columns:

- `frequency`: `seasonal` (period 4) or `monthly` (period 12).
- `date`: last day of the block (DJF ends in February; the next seasons
  end in May, August and November).
- `TXm, TNm, TXx, TXn, TNx, TNn`, in °C, all six response variables.

There are **539 complete seasons** (MAM 1892–SON 2026) and **1,619 complete
months** (January 1892–November 2026). The incomplete first DJF is omitted.
The main model reads the seasonal rows; the monthly sensitivity reads the
monthly rows. Both use the same file and retain their original modelling
specification.

Historical values derive from the original RMI daily record up to September
2023 for months and JJA 2023 for complete seasons. All later summaries are
obtained from the official KMI/RMI climatological reports, replacing the
mixed Meteostat/Meteociel extension. Mid-month source changes are avoided.
See [SOURCES.md](SOURCES.md) for precise extraction and validation details.

The default data path is configured in `research/config/main.json`. To keep
the previous manuscript endpoint when comparing revised fits, add
`"end": "2026-08-31"` to the `data` section for the fit; the CSV itself retains
all complete available periods through November 2026. A new endpoint changes
the fit and also the available validation data.

**Private research input:** the data are not covered by the MIT software
license. This file is present in the private research ZIP but excluded from
normal Git additions and source distributions until redistribution rights
are confirmed. Public code users can place an authorized file with the same
schema at this path.
