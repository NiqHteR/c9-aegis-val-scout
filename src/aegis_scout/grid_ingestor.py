"""Dual-Mode VALORANT Telemetry Ingestor v4: Nested Official GRID (.jsonl.zst + meta/games.csv) & Pro Synthetic VCT/GC."""
from __future__ import annotations

import csv
import gzip
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

from .map_geometry import MAP_SCHEMATICS


@dataclass
class RoundTelemetry:
    series_id: str
    game_id: str
    round_num: int
    map_name: str
    team_name: str
    tier: str
    side: str
    round_phase: str
    sniper_credits: int
    team_mean_credits: float
    loss_streak: int
    prev_op_survived: int
    ult_orb_delta: int
    score_diff: int
    sniper_agent_aggro: float
    operator_fielded: int
    hold_corridor_id: str
    hold_x: float
    hold_y: float
    hold_angle_deg: float
    first_contact_sec: float
    opening_kill_by_op: int


TEAM_ARCHETYPES: Dict[str, Dict[str, float]] = {
    "Cloud9 VCT": {"op_affinity": 0.62, "early_peek_rate": 0.58, "save_discipline": 0.72, "tier": 0.0},
    "Cloud9 White GC": {"op_affinity": 0.68, "early_peek_rate": 0.64, "save_discipline": 0.75, "tier": 1.0},
    "Apex Aggro Collective": {"op_affinity": 0.84, "early_peek_rate": 0.81, "save_discipline": 0.45, "tier": 0.0},
    "Sentinel Anchor Guild": {"op_affinity": 0.48, "early_peek_rate": 0.28, "save_discipline": 0.86, "tier": 1.0},
}


def load_valid_grid_game_ids(grid_dir: Path) -> Tuple[List[str], int]:
    games_csv = grid_dir / "meta" / "games.csv"
    if not games_csv.is_file():
        return [], 0
    valid_ids: List[str] = []
    dropped_invalid = 0
    with games_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sv = str(row.get("session_valid", "True")).strip().lower()
            gid = str(row.get("game_id") or row.get("id") or "").strip()
            if sv == "true" and gid:
                valid_ids.append(gid)
            else:
                dropped_invalid += 1
    return valid_ids, dropped_invalid


def is_git_lfs_pointer(feed_path: Path) -> bool:
    try:
        if not feed_path.is_file() or feed_path.stat().st_size >= 256:
            return False
        return b"git-lfs.github.com" in feed_path.read_bytes()[:96]
    except OSError:
        return False


def _iter_jsonl_lines(feed_path: Path) -> Iterable[str]:
    if is_git_lfs_pointer(feed_path):
        return
    if feed_path.suffix == ".zst":
        try:
            import zstandard as zstd

            with feed_path.open("rb") as raw:
                dctx = zstd.ZstdDecompressor()
                with dctx.stream_reader(raw) as reader:
                    text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
                    for line in text_stream:
                        if line.strip():
                            yield line
            return
        except ImportError:
            import shutil as _sh, subprocess as _sp
            zstd_bin = _sh.which("zstd")
            if not zstd_bin:
                return
            proc = _sp.Popen([zstd_bin, "-dc", str(feed_path)], stdout=_sp.PIPE, stderr=_sp.DEVNULL, text=True, encoding="utf-8", errors="replace")
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    if line.strip():
                        yield line
            finally:
                proc.stdout.close()
                proc.wait()
            return
    elif feed_path.suffix == ".gz":
        with gzip.open(feed_path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.strip():
                    yield line
    else:
        with feed_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.strip():
                    yield line


def parse_grid_envelope_line(raw_obj: Dict[str, object], valid_set: set) -> List[RoundTelemetry]:
    out: List[RoundTelemetry] = []
    series_id = str(raw_obj.get("seriesId") or raw_obj.get("series_id") or "grid_s1")
    sub_events = raw_obj.get("events") if isinstance(raw_obj.get("events"), list) else [raw_obj]

    for ev in sub_events:
        if not isinstance(ev, dict):
            continue
        ev_type = str(ev.get("type") or ev.get("action") or "")
        if ev_type not in {
            "round-started",
            "player-bought-item",
            "round_telemetry",
            "game-started-round",
            "player-killed-player",
        }:
            continue

        actor_state = ev.get("actor", {}) if isinstance(ev.get("actor"), dict) else {}
        series_state = ev.get("seriesState", {}) if isinstance(ev.get("seriesState"), dict) else {}
        gid = str(
            ev.get("gameId")
            or ev.get("game_id")
            or series_state.get("currentGameId")
            or raw_obj.get("gameId")
            or "grid_g1"
        )
        if valid_set and gid not in valid_set:
            continue

        mname = str(ev.get("mapName") or series_state.get("mapName") or "Ascent").title()
        if mname not in MAP_SCHEMATICS:
            mname = "Ascent"
        corridors = MAP_SCHEMATICS[mname]["corridors"]
        c0 = corridors[0]

        item_name = str(
            ev.get("itemName")
            or (ev.get("target", {}) if isinstance(ev.get("target"), dict) else {}).get("name", "")
        ).lower()
        creds = int(
            ev.get("sniperCredits")
            or actor_state.get("money")
            or actor_state.get("credits")
            or (4900 if "operator" in item_name else 3900)
        )
        op_flag = int(bool(ev.get("operatorFielded", ("operator" in item_name) or (creds >= 4700))))
        dx = c0.target_xy[0] - c0.anchor_xy[0]
        dy = c0.target_xy[1] - c0.anchor_xy[1]
        pos = actor_state.get("position", {}) if isinstance(actor_state.get("position"), dict) else {}

        out.append(
            RoundTelemetry(
                series_id=series_id,
                game_id=gid,
                round_num=int(ev.get("roundNumber") or series_state.get("roundNumber") or 1),
                map_name=mname,
                team_name=str(ev.get("teamName") or actor_state.get("teamName") or "Cloud9 VCT"),
                tier="VCT",
                side=str(ev.get("side") or actor_state.get("side") or "DEF").upper()[:3],
                round_phase="FULL_BUY" if creds >= 3900 else ("PISTOL" if creds <= 900 else "ECO_FORCE"),
                sniper_credits=creds,
                team_mean_credits=float(ev.get("teamMeanCredits", creds)),
                loss_streak=int(ev.get("lossStreak", 0)),
                prev_op_survived=int(ev.get("prevOpSurvived", 0)),
                ult_orb_delta=int(ev.get("ultOrbDelta", 0)),
                score_diff=int(ev.get("scoreDiff", 0)),
                sniper_agent_aggro=0.80,
                operator_fielded=op_flag,
                hold_corridor_id=c0.corridor_id,
                hold_x=float(ev.get("holdX") or pos.get("x") or c0.anchor_xy[0]),
                hold_y=float(ev.get("holdY") or pos.get("y") or c0.anchor_xy[1]),
                hold_angle_deg=float(math.degrees(math.atan2(dy, dx))),
                first_contact_sec=float(ev.get("firstContactSec", 11.5)),
                opening_kill_by_op=int(ev.get("openingKillByOp", op_flag)),
            )
        )
    return out


def ingest_grid_directory(grid_dir: Path, max_events: int = 25000) -> Tuple[List[RoundTelemetry], Dict[str, object]]:
    valid_ids, dropped_invalid = load_valid_grid_game_ids(grid_dir)
    valid_set = set(valid_ids)
    candidate_feeds = sorted(
        fp for fp in grid_dir.rglob("*.jsonl*")
        if fp.is_file() and "lol" not in fp.as_posix().lower() and not is_git_lfs_pointer(fp)
    )
    records: List[RoundTelemetry] = []
    parsed_events = 0

    for fp in candidate_feeds:
        for line in _iter_jsonl_lines(fp):
            parsed_events += 1
            if parsed_events > max_events:
                break
            try:
                raw_obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(raw_obj, dict):
                records.extend(parse_grid_envelope_line(raw_obj, valid_set))
        if parsed_events > max_events:
            break

    meta = {
        "mode": "GRID_LOCAL_STARTER",
        "valid_games_count": len(valid_ids),
        "dropped_invalid_sessions": dropped_invalid,
        "candidate_feeds_found": len(candidate_feeds),
        "parsed_records": len(records),
    }
    return records, meta


def generate_synthetic_pro_benchmark(n_series: int = 75, seed: int = 2026) -> Tuple[List[RoundTelemetry], Dict[str, object]]:
    rng = np.random.default_rng(seed)
    map_names = list(MAP_SCHEMATICS.keys())
    team_names = list(TEAM_ARCHETYPES.keys())
    records: List[RoundTelemetry] = []

    for s_idx in range(n_series):
        map_name = map_names[s_idx % len(map_names)]
        team_name = team_names[s_idx % len(team_names)]
        arch = TEAM_ARCHETYPES[team_name]
        tier_str = "Game Changers" if arch["tier"] > 0.5 else "VCT"
        corridors = MAP_SCHEMATICS[map_name]["corridors"]

        prev_op_survived = 0
        loss_streak = 0
        score_diff = 0
        sniper_credits = 800

        for r_num in range(1, 25):
            side = "DEF" if r_num <= 12 else "ATK"
            if r_num in (1, 13):
                sniper_credits = 800
                team_mean = 800.0
                prev_op_survived = 0
                loss_streak = 0
                phase = "PISTOL"
            else:
                base_inc = 3000 if (prev_op_survived or rng.random() > 0.46) else (1900 + min(loss_streak, 2) * 500)
                spent_prev = 600 if sniper_credits < 3600 else (0 if prev_op_survived else 3900)
                retained = max(0, sniper_credits - spent_prev)
                sniper_credits = int(np.clip(retained + base_inc + rng.integers(0, 650), 1500, 9000))
                team_mean = float(np.clip(sniper_credits + rng.normal(-350.0, 520.0), 1500.0, 8500.0))
                phase = "FULL_BUY" if team_mean >= 3900 else "ECO_FORCE"

            ult_delta = int(rng.integers(-3, 4))
            agent_aggro = float(np.clip(arch["early_peek_rate"] + rng.normal(0.0, 0.08), 0.15, 0.98))
            can_afford_op = 1.0 if (sniper_credits >= 4700 or prev_op_survived == 1) else 0.0

            map_op_bonus = 0.45 if map_name in ("Ascent", "Haven", "Sunset") else 0.15
            logit = (
                -4.35
                + 3.65 * can_afford_op
                + 2.40 * prev_op_survived
                + 1.55 * (1.0 if side == "DEF" else 0.0)
                + 1.85 * (arch["op_affinity"] - 0.5)
                + 0.00042 * max(0, sniper_credits - 4200)
                + 0.28 * (team_mean - 3800.0) / 1000.0
                - 0.22 * loss_streak
                + 0.09 * score_diff
                + map_op_bonus
            )
            prob_op = 1.0 / (1.0 + math.exp(-max(min(logit, 15.0), -15.0)))
            if can_afford_op < 0.5 and prev_op_survived == 0:
                prob_op *= 0.03
            op_fielded = int(rng.random() < prob_op)

            weights = np.array(
                [
                    c.base_lethality * (1.25 if (idx == 0 and agent_aggro > 0.55) else 1.0)
                    for idx, c in enumerate(corridors)
                ],
                dtype=float,
            )
            weights /= weights.sum()
            c_idx = int(rng.choice(len(corridors), p=weights))
            chosen = corridors[c_idx]

            jitter_scale = 1.8 if op_fielded else 3.4
            hx = float(np.clip(chosen.anchor_xy[0] + rng.normal(0.0, jitter_scale), 3.0, 97.0))
            hy = float(np.clip(chosen.anchor_xy[1] + rng.normal(0.0, jitter_scale), 3.0, 97.0))
            dx = chosen.target_xy[0] - hx
            dy = chosen.target_xy[1] - hy
            angle_deg = float(math.degrees(math.atan2(dy, dx)) + rng.normal(0.0, 4.0))

            mean_contact = 9.5 if (op_fielded and agent_aggro > 0.6) else (15.5 if op_fielded else 21.0)
            contact_sec = float(np.clip(rng.gamma(shape=4.0, scale=mean_contact / 4.0), 2.5, 65.0))
            op_fk = int(op_fielded == 1 and (rng.random() < chosen.base_lethality * (1.15 if side == "DEF" else 0.90)))

            records.append(
                RoundTelemetry(
                    series_id=f"SYN_S{s_idx + 1:03d}",
                    game_id=f"SYN_G{s_idx + 1:03d}",
                    round_num=r_num,
                    map_name=map_name,
                    team_name=team_name,
                    tier=tier_str,
                    side=side,
                    round_phase=phase,
                    sniper_credits=sniper_credits,
                    team_mean_credits=round(team_mean, 1),
                    loss_streak=loss_streak,
                    prev_op_survived=prev_op_survived,
                    ult_orb_delta=ult_delta,
                    score_diff=score_diff,
                    sniper_agent_aggro=round(agent_aggro, 3),
                    operator_fielded=op_fielded,
                    hold_corridor_id=chosen.corridor_id,
                    hold_x=round(hx, 2),
                    hold_y=round(hy, 2),
                    hold_angle_deg=round(angle_deg, 2),
                    first_contact_sec=round(contact_sec, 2),
                    opening_kill_by_op=op_fk,
                )
            )

            round_won = (op_fk == 1 and rng.random() < 0.74) or (op_fk == 0 and rng.random() < 0.46)
            if round_won:
                score_diff += 1
                loss_streak = 0
                prev_op_survived = int(op_fielded == 1 and rng.random() < 0.68)
            else:
                score_diff -= 1
                loss_streak = min(loss_streak + 1, 4)
                prev_op_survived = int(op_fielded == 1 and arch["save_discipline"] > rng.random() * 1.35)

    meta = {
        "mode": "DETERMINISTIC_SYNTHETIC_VCT_GC",
        "series_count": n_series,
        "rounds_count": len(records),
        "maps": map_names,
        "teams": team_names,
        "seed": seed,
    }
    return records, meta
