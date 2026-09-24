-- GDELT 2.0 event-level extract for the Red Sea / Gulf of Aden corridor.
-- Version: v2  ->  cache file data/raw/gdelt_events_2019_2026_v2.parquet
-- Bump the version suffix in src/config.py whenever this query changes.
--
-- Design: filter in the cloud, clean locally. The query only reduces the
-- table to an event-level subset; deduplication, type casting, range checks,
-- code mapping and daily aggregation all happen in src/clean.py.
--
-- _PARTITIONTIME is the pseudo-column that drives partition pruning. Filtering
-- on SQLDATE alone would not reduce billed bytes: SQLDATE is an ordinary
-- column that BigQuery reads in full before discarding rows. In this table the
-- partition is keyed on the event date (checked: partition 2024-02-12 holds only
-- SQLDATE 20240212, with DATEADDED running to 2025-02-11), so late reports of an
-- event are included. C2 re-checks the SQLDATE window locally.
--
-- ActionGeo_CountryCode is FIPS 10-4, not ISO: Yemen = YM, Somalia = SO,
-- Eritrea = ER, Djibouti = DJ. Mapped to ISO-3 locally in cleaning step C5.
-- Actor*CountryCode fields are CAMEO actor codes, already ISO-3 style (YEM, USA).
--
-- Geography (v2). An event is kept if ANY of these holds:
--   1. it is located in one of the four Bab el-Mandeb / Gulf of Aden states;
--   2. a Yemeni or Houthi-named actor is involved, wherever it is located.
--      Houthi missile and drone campaigns are geocoded to their targets
--      (Israel, US, UK), so a location rule alone would miss them;
--   3. it is geocoded to a named waterway of the corridor. GDELT places "Red
--      Sea" events at "Red Sea, Djibouti (general)", so most maritime
--      incidents already fall under rule 1; this rule adds Gulf of Aden
--      (ocean-coded), Gulf of Suez and Suez locations.
-- Egypt and Saudi Arabia enter only through rules 2 and 3. Taking every
-- Egyptian and Saudi event would triple the extract with Cairo and Riyadh
-- politics and Gaza-border (Rafah) reporting, which co-moves with the Red Sea
-- crisis for reasons unrelated to shipping and would confound the lag
-- analysis (E8).
--
-- Two flags are computed in-query because the name columns they need are long
-- strings that are not otherwise kept:
--   geo_water    location names a corridor waterway (Red Sea, Gulf of Aden,
--                Bab el-Mandeb, Suez)
--   actor_houthi an actor name mentions the Houthis / Ansar Allah
--                (checked after the v2 run: matches no event. GDELT codes the
--                Houthis as generic Yemeni actors, YEM / YEMREB, so the local
--                pipeline uses "Yemeni actor located outside Yemen" instead;
--                see C5. Kept so the cache still matches this query.)
--
-- SOURCEURL is reduced to its host with NET.HOST: the full URL is ~60% of the
-- cache size and only the outlet is used (distinct-outlet counts, R2 digest).
-- Host normalisation (lower-case, strip www.) is left to C5.
--
-- Last run 2026-09-23: 108.22 GiB processed, 2,634,319 events, 31.9 MB Parquet.

SELECT
  GLOBALEVENTID,
  SQLDATE,
  EventCode,
  EventRootCode,
  QuadClass,
  GoldsteinScale,
  NumMentions,
  NumSources,
  NumArticles,
  AvgTone,
  ActionGeo_CountryCode,
  Actor1CountryCode,
  Actor2CountryCode,
  NET.HOST(SOURCEURL) AS source_host,
  REGEXP_CONTAINS(IFNULL(ActionGeo_FullName, ''),
                  r'(?i)red sea|gulf of aden|mandab|mandeb|suez') AS geo_water,
  REGEXP_CONTAINS(CONCAT(IFNULL(Actor1Name, ''), ' ', IFNULL(Actor2Name, '')),
                  r'(?i)houthi|huthi|ansar ?allah') AS actor_houthi
FROM `gdelt-bq.gdeltv2.events_partitioned`
WHERE _PARTITIONTIME >= TIMESTAMP('2019-01-01')
  AND _PARTITIONTIME <  TIMESTAMP('2026-09-14')
  AND (
    ActionGeo_CountryCode IN ('YM', 'ER', 'DJ', 'SO')
    OR Actor1CountryCode = 'YEM'
    OR Actor2CountryCode = 'YEM'
    OR REGEXP_CONTAINS(CONCAT(IFNULL(Actor1Name, ''), ' ', IFNULL(Actor2Name, '')),
                       r'(?i)houthi|huthi|ansar ?allah')
    OR REGEXP_CONTAINS(IFNULL(ActionGeo_FullName, ''),
                       r'(?i)red sea|gulf of aden|mandab|mandeb|suez')
  )
