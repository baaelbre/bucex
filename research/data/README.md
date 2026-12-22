# Uccle seasonal temperature input

The only research data file is `Uccle_summaries.csv`, read directly. There are
539 complete meteorological seasons, MAM 1892–SON 2026, with four observations
per year. The initial incomplete winter is omitted. Each row has:

`date,TXm,TNm,TXx,TXn,TNx,TNn`

The date is the block end (February, May, August or November); all temperature
summaries are in °C. There is no daily input or runtime aggregation.

The first 526 seasonal rows derive from the original RMI daily data and are
unchanged. The remaining 13 seasons (SON 2023–SON 2026) use official KMI/RMI
climatological reports. See [SOURCES.md](SOURCES.md) for extraction,
verification and precise source URLs.

The default data path in `research/config/main.json` is this file. To fit
through the earlier manuscript endpoint, set `data.end` to `2026-08-31`.
The supplied private research CSV is not covered by the software MIT licence.
Keep it out of Git/public distributions pending KMI's redistribution permission.

The local ignore rule prevents accidental additions of this data file. If
building a public source distribution from an older checkout, also exclude
`research/data/Uccle_summaries.csv` in the root `MANIFEST.in`.
