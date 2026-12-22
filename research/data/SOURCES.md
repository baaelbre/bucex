# Uccle summary provenance (22 December 2026)

The historical RMI daily temperature record was supplied for UGent research
under agreement 2023-UI-ED-044 (24 October 2023). The original supplied
daily file was preserved in the preceding private archive; this ZIP only
contains the precomputed model inputs. No historical observations were
modified. Historical means retain their computed precision.

- Monthly rows: daily-record statistics through September 2023 (1,581
  months). October 2023–November 2026 (38 months) from official KMI reports:
  TXm/TNm from published monthly tables, TXx/TNn from official SVG graph
  labels, TXn/TNx reconstructed from the daily temperature range bars in the
  SVG using their labelled affine temperature axis (0.1 °C precision).
- Seasonal rows: daily-record statistics through JJA 2023 (526 seasons).
  SON 2023–SON 2026 (13 seasons) use KMI's published seasonal mean daily
  TX and TN (not averages of rounded monthly means). Seasonal TXx/TNx are
  maxima of their monthly counterparts; seasonal TXn/TNn are minima.
  September 2023 in the first updated season uses the original RMI record.
  All seasonal blocks use meteorological seasons and are identified by their
  end date.
- Validation: 39 monthly graph reconstructions (including September 2023)
  contain exactly one bar per calendar day; the inferred graph axes match
  the printed labels; all 78 graph mean checks round to the bulletin
  means. Every original September 2023 TX/TN value (60) agrees with the
  graph reconstruction rounded to 0.1 °C. All chart extrema agree with
  the printed graph values except a rounding tie for January 2026 TNn:
  -3.85 °C in the graph, -3.8 °C in its explicit label, which is used.
  The two inner extremes TXn/TNx remain chart-derived, rather than
  individually certified monthly statistics. For all 13 updated seasons,
  day-weighted monthly graph means agree with the corresponding published
  seasonal TXm/TNm to 0.1 °C (unrounded discrepancies at most 0.0462 °C).
  The overlap check supports consistency but does not independently establish
  long-term homogeneity. Request an updated authoritative daily series for
  final scientific confirmation.

## Licensing

The research-use agreement for the 2023 supplied observations restricts
redistribution. The separately released NOISELESS monthly product and AWS
data have open licences, but are not the same daily station record. The
general KMI website terms restrict reproduction of website data unless
otherwise specified:
https://www.meteo.be/nl/over-het-kmi/juridische-informatie/gebruiksvoorwaarden

The supplied CSV is for private research verification. Confirm the
appropriate licence and permission to redistribute the actual six derived
summary series with KMI before publication. Do not publish this private
archive as an open dataset. The source distribution and Git ignore rules
exclude the CSV by default.

## Official monthly source URLs

- 2023-09: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2023/september) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202309/Fig1b_TXTN_202309_nl.svg)
- 2023-10: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2023/oktober) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202310/Fig1b_TXTN_202310_nl.svg)
- 2023-11: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2023/november-2023) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202311/Fig1b_TXTN_202311_nl.svg)
- 2023-12: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2023/december) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202312/Fig1b_TXTN_202312_nl.svg)
- 2024-01: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2024/januari) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202401/Fig1b_TXTN_202401_nl.svg)
- 2024-02: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2024/februari) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202402/Fig1b_TXTN_202402_nl.svg)
- 2024-03: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2024/maart) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202403/Fig1b_TXTN_202403_nl.svg)
- 2024-04: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2024/april) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202404/Fig1b_TXTN_202404_nl.svg)
- 2024-05: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2024/mei) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202405/Fig1b_TXTN_202405_nl.svg)
- 2024-06: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2024/juni) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202406/Fig1b_TXTN_202406_nl.svg)
- 2024-07: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2024/juli) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202407/Fig1b_TXTN_202407_nl.svg)
- 2024-08: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2024/augustus) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202408/Fig1b_TXTN_202408_nl.svg)
- 2024-09: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2024/september) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202409/Fig1b_TXTN_202409_nl.svg)
- 2024-10: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2024/oktober) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202410/Fig1b_TXTN_202410_nl.svg)
- 2024-11: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2024/november) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202411/Fig1b_TXTN_202411_nl.svg)
- 2024-12: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2024/december) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202412/Fig1b_TXTN_202412_nl.svg)
- 2025-01: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2025/januari) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202501/Fig1b_TXTN_202501_nl.svg)
- 2025-02: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2025/februari) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202502/Fig1b_TXTN_202502_nl.svg)
- 2025-03: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2025/maart) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202503/Fig1b_TXTN_202503_nl.svg)
- 2025-04: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2025/april) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202504/Fig1b_TXTN_202504_nl.svg)
- 2025-05: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2025/mei) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202505/Fig1b_TXTN_202505_nl.svg)
- 2025-06: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2025/juni) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202506/Fig1b_TXTN_202506_nl.svg)
- 2025-07: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2025/juli) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202507/Fig1b_TXTN_202507_nl.svg)
- 2025-08: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2025/augustus) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202508/Fig1b_TXTN_202508_nl.svg)
- 2025-09: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2025/september) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202509/Fig1b_TXTN_202509_nl.svg)
- 2025-10: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2025/oktober) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202510/Fig1b_TXTN_202510_nl.svg)
- 2025-11: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2025/november) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202511/Fig1b_TXTN_202511_nl.svg)
- 2025-12: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2025/december) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202512/Fig1b_TXTN_202512_nl.svg)
- 2026-01: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2026/januari) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202601/Fig1b_TXTN_202601_nl.svg)
- 2026-02: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2026/februari) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202602/Fig1b_TXTN_202602_nl.svg)
- 2026-03: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2026/maart) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202603/Fig1b_TXTN_202603_nl.svg)
- 2026-04: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2026/april) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202604/Fig1b_TXTN_202604_nl.svg)
- 2026-05: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2026/mei) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202605/Fig1b_TXTN_202605_nl.svg)
- 2026-06: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2026/juni) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202606/Fig1b_TXTN_202606_nl.svg)
- 2026-07: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2026/juli) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202607/Fig1b_TXTN_202607_nl.svg)
- 2026-08: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2026/augustus) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202608/Fig1b_TXTN_202608_nl.svg)
- 2026-09: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2026/september) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202609/Fig1b_TXTN_202609_nl.svg)
- 2026-10: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2026/oktober) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202610/Fig1b_TXTN_202610_nl.svg)
- 2026-11: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2026/november) · [temperature SVG](https://www.meteo.be/resources/climatology/img/climate_summary/202611/Fig1b_TXTN_202611_nl.svg)

## Official seasonal mean source URLs

- 2023-11: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2023/herfst)
- 2024-02: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2024/winter)
- 2024-05: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2024/lente)
- 2024-08: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2024/zomer)
- 2024-11: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2024/herfst)
- 2025-02: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2025/winter)
- 2025-05: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2025/lente)
- 2025-08: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2025/zomer)
- 2025-11: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2025/herfst)
- 2026-02: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2026/winter)
- 2026-05: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2026/lente)
- 2026-08: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2026/zomer)
- 2026-11: [report](https://www.meteo.be/nl/klimaat/klimaat-van-belgie/klimatologisch-overzicht/2026/herfst)
