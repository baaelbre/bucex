# Uccle seasonal temperature input

The private project contains one input file, `Uccle_summaries.csv`, with 539 complete seasons from MAM 1892 through SON 2026. The first incomplete winter is omitted. Each block ends on the last day of February, May, August or November. The loader requires an uninterrupted quarterly calendar.

| Columns | Definition |
|---|---|
| `date` | Last day of the season |
| `TXm`, `TNm` | Mean daily maximum and minimum temperatures |
| `TXx`, `TNx` | Highest daily maximum and minimum temperatures |
| `TXn`, `TNn` | Lowest daily maximum and minimum temperatures |

Temperatures are in °C. All seasonal summaries are precomputed. The last row is dated 2026-11-30. See [SOURCES.md](SOURCES.md) for provenance.

The observations have separate access terms. Keep the CSV and the private project ZIP out of public releases. The source distribution and Python wheel exclude the CSV.
