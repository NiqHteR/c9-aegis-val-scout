# Esports Data & Trademark Non-Endorsement Notice

C9 AEGIS is open-sourced under the MIT License (`LICENSE`).

- **Riot Games Legal Jibber Jabber Notice:** C9 AEGIS isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.
- **GRID Tournament Data Hygiene:** Official hackathon schema adapters (`src/aegis_scout/grid_ingestor.py`) read local `stl-hackathon-2026-grid-starter` telemetry strictly via external environment pointers (`STL_DATA_DIR`). No raw GRID match feeds (`.jsonl.zst`, `games.csv`, `series.csv`, `.duckdb`) are stored or redistributed in this repository, verified on every commit by `scripts/check_license_clean.py`.
