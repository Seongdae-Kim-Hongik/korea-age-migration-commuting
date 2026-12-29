# Age-specific migration and commuting across 229 Korean districts

Code only. No data or result tables are included.

## Data
- 2% sample of the Population and Housing Census (persons), 2005-2020, Statistics Korea MDIS (https://mdis.kostat.go.kr), converted to one parquet file. Set `CENSUS_PARQUET`.
- A polygon file of 229 districts (EPSG:5179) with fields `sigungu_cd`, `sigungu_nm`, `region`. Set `DISTRICT_SHP`.

## Run
    pip install -r requirements.txt
    python analysis.py
    python figures.py
