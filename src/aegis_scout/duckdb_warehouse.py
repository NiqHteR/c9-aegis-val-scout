"""Embedded DuckDB / SQLite Analytical Telemetry Store for Fast SQL Coaching Rollups (Zero Disk Leak)."""
from __future__ import annotations

import sqlite3
from typing import Dict, List

from .grid_ingestor import RoundTelemetry

try:
    import duckdb
    HAS_DUCKDB = True
except Exception:
    HAS_DUCKDB = False


def run_analytical_sql_rollups(records: List[RoundTelemetry]) -> Dict[str, object]:
    rows_tuple = [
        (
            r.team_name,
            r.map_name,
            r.side,
            r.round_phase,
            int(r.sniper_credits),
            int(r.prev_op_survived),
            int(r.operator_fielded),
            r.hold_corridor_id,
            float(r.first_contact_sec),
            int(r.opening_kill_by_op),
        )
        for r in records
    ]

    q_econ = """
        SELECT
            CASE
                WHEN prev_op_survived = 1 THEN '1_Carryover_Op_Saved'
                WHEN sniper_credits >= 5700 THEN '2_Full_Armor_Op_5700+'
                WHEN sniper_credits >= 4700 THEN '3_Glass_Cannon_4700_5699'
                WHEN sniper_credits >= 3600 THEN '4_Rifle_Or_Team_Hero_Drop'
                ELSE '5_Pistol_Or_Save_Eco'
            END AS econ_bracket,
            COUNT(*) AS rounds,
            ROUND(AVG(CAST(operator_fielded AS DOUBLE)), 4) AS op_rate,
            ROUND(AVG(CAST(opening_kill_by_op AS DOUBLE)), 4) AS op_fk_rate
        FROM round_telemetry
        GROUP BY 1
        ORDER BY 1
    """

    q_corridors = """
        SELECT
            map_name,
            hold_corridor_id,
            COUNT(*) AS op_holds,
            ROUND(AVG(CAST(opening_kill_by_op AS DOUBLE)), 4) AS fk_conversion,
            ROUND(AVG(first_contact_sec), 2) AS avg_contact_sec
        FROM round_telemetry
        WHERE operator_fielded = 1 AND side = 'DEF'
        GROUP BY 1, 2
        ORDER BY fk_conversion DESC, op_holds DESC
        LIMIT 8
    """

    if HAS_DUCKDB:
        con = duckdb.connect(":memory:")
        con.execute(
            """
            CREATE TABLE round_telemetry (
                team_name VARCHAR, map_name VARCHAR, side VARCHAR, round_phase VARCHAR,
                sniper_credits INTEGER, prev_op_survived INTEGER, operator_fielded INTEGER,
                hold_corridor_id VARCHAR, first_contact_sec DOUBLE, opening_kill_by_op INTEGER
            )
            """
        )
        con.executemany("INSERT INTO round_telemetry VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_tuple)
        econ_rows = con.execute(q_econ).fetchall()
        corr_rows = con.execute(q_corridors).fetchall()
        con.close()
        engine_used = f"DuckDB v{duckdb.__version__} (:memory:)"
    else:
        con_sq = sqlite3.connect(":memory:")
        con_sq.execute(
            """
            CREATE TABLE round_telemetry (
                team_name TEXT, map_name TEXT, side TEXT, round_phase TEXT,
                sniper_credits INTEGER, prev_op_survived INTEGER, operator_fielded INTEGER,
                hold_corridor_id TEXT, first_contact_sec REAL, opening_kill_by_op INTEGER
            )
            """
        )
        con_sq.executemany("INSERT INTO round_telemetry VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_tuple)
        econ_rows = con_sq.execute(q_econ.replace("DOUBLE", "REAL")).fetchall()
        corr_rows = con_sq.execute(q_corridors.replace("DOUBLE", "REAL")).fetchall()
        con_sq.close()
        engine_used = "SQLite3 (:memory: fallback)"

    return {
        "sql_engine": engine_used,
        "economy_brackets": [
            {"bracket": r[0], "rounds": int(r[1]), "op_rate": float(r[2]), "op_fk_rate": float(r[3])}
            for r in econ_rows
        ],
        "top_lethal_corridors": [
            {
                "map_name": r[0],
                "corridor_id": r[1],
                "op_holds": int(r[2]),
                "fk_conversion": float(r[3]),
                "avg_contact_sec": float(r[4]),
            }
            for r in corr_rows
        ],
    }
