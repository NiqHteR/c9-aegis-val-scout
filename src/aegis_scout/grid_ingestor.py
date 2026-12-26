"""Dual-Mode VALORANT Telemetry Ingestor v6.4: Deep Official GRID (.jsonl.zst + meta/games.csv) Round Aggregator & Pro VCT/GC Benchmark."""
from __future__ import annotations

from collections import Counter
import csv
import gzip
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
from typing import Dict, Iterable, List, Optional, Tuple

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

MAP_ALIAS_TO_SCHEMATIC: Dict[str, str] = {
    "ascent": "Ascent",
    "haven": "Haven",
    "lotus": "Lotus",
    "bind": "Bind",
    "sunset": "Sunset",
    "split": "Sunset",
    "icebox": "Ascent",
    "breeze": "Ascent",
    "fracture": "Bind",
    "pearl": "Sunset",
    "abyss": "Ascent",
    "corrode": "Sunset",
}


def is_git_lfs_pointer(feed_path: Path) -> bool:
    try:
        if not feed_path.is_file() or feed_path.stat().st_size >= 256:
            return False
        return b"git-lfs.github.com" in feed_path.read_bytes()[:96]
    except OSError:
        return False


def load_valid_grid_game_ids(grid_dir: Path) -> Tuple[List[str], int]:
    games_csvs = [grid_dir / "meta" / "games.csv", *grid_dir.rglob("games.csv")]
    games_csv = next((p for p in games_csvs if p.is_file()), None)
    if games_csv is None:
        return [], 0
    valid_ids: List[str] = []
    dropped_invalid = 0
    with games_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sv = str(row.get("session_valid", "True")).strip().lower()
            gid = str(row.get("game_id") or row.get("id") or "").strip()
            if sv in ("true", "1", "yes", "") and gid:
                valid_ids.append(gid)
            elif gid:
                dropped_invalid += 1
    return valid_ids, dropped_invalid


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
            zstd_bin = shutil.which("zstd")
            if not zstd_bin:
                return
            proc = subprocess.Popen(
                [zstd_bin, "-dc", str(feed_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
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


def _extract_nested_dict(d: object, *keys: str) -> dict:
    cur = d
    for k in keys:
        if isinstance(cur, dict) and isinstance(cur.get(k), dict):
            cur = cur[k]
        else:
            return {}
    return cur if isinstance(cur, dict) else {}


def _normalize_side(raw_side: object) -> str:
    s = str(raw_side or "").strip().lower()
    if s.startswith(("def", "ct", "blue")):
        return "DEF"
    if s.startswith(("att", "atk", "t", "red")):
        return "ATK"
    return "DEF"


def _normalize_map(raw_map: object) -> str:
    m = str(raw_map or "").strip().lower()
    if not m:
        return "Ascent"
    for k, v in MAP_ALIAS_TO_SCHEMATIC.items():
        if k in m:
            return v
    t = m.title()
    return t if t in MAP_SCHEMATICS else "Ascent"


def _has_operator_in_inventory(obj: object) -> bool:
    if isinstance(obj, str):
        return "operator" in obj.lower()
    if isinstance(obj, dict):
        for k in ("name", "itemName", "weaponName", "id", "displayName"):
            v = obj.get(k)
            if isinstance(v, str) and "operator" in v.lower():
                return True
        for subk in ("items", "inventory", "weapons", "loadout", "weapon"):
            if subk in obj and _has_operator_in_inventory(obj[subk]):
                return True
    elif isinstance(obj, list):
        return any(_has_operator_in_inventory(x) for x in obj)
    return False


def _extract_credits_from_actor(actor: dict, actor_st: dict, ev: dict) -> Optional[int]:
    for src in (ev, actor_st, actor, _extract_nested_dict(actor_st, "game")):
        if not isinstance(src, dict):
            continue
        for key in ("sniperCredits", "money", "credits", "netWorth", "loadoutValue", "cash"):
            val = src.get(key)
            if isinstance(val, (int, float)) and 0 <= float(val) <= 16000:
                return int(val)
    return None


def _normalize_xy_to_100(raw_x: object, raw_y: object, default_xy: Tuple[float, float]) -> Tuple[float, float]:
    if isinstance(raw_x, (int, float)) and isinstance(raw_y, (int, float)):
        fx, fy = float(raw_x), float(raw_y)
        if 0.0 <= fx <= 100.0 and 0.0 <= fy <= 100.0:
            return round(float(np.clip(fx, 3.0, 97.0)), 2), round(float(np.clip(fy, 3.0, 97.0)), 2)
        nx = 50.0 + 36.0 * math.tanh(fx / 4500.0)
        ny = 50.0 + 36.0 * math.tanh(fy / 4500.0)
        return round(float(np.clip(nx, 3.0, 97.0)), 2), round(float(np.clip(ny, 3.0, 97.0)), 2)
    return default_xy


def parse_grid_envelope_line(
    raw_obj: Dict[str, object],
    valid_set: set,
    fallback_series_id: str = "grid_s1",
) -> List[RoundTelemetry]:
    out: List[RoundTelemetry] = []
    series_id = str(raw_obj.get("seriesId") or raw_obj.get("series_id") or fallback_series_id)
    top_ss = raw_obj.get("seriesState") if isinstance(raw_obj.get("seriesState"), dict) else {}
    if series_id == "grid_s1" and isinstance(top_ss.get("id"), (str, int)):
        series_id = str(top_ss["id"])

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
            "team-won-round",
        }:
            continue

        actor = ev.get("actor") if isinstance(ev.get("actor"), dict) else {}
        actor_st = actor.get("state") if isinstance(actor.get("state"), dict) else {}
        target = ev.get("target") if isinstance(ev.get("target"), dict) else {}
        target_st = target.get("state") if isinstance(target.get("state"), dict) else {}
        ss = ev.get("seriesState") if isinstance(ev.get("seriesState"), dict) else top_ss

        team_lookup: Dict[str, str] = {}
        if isinstance(ss.get("teams"), list):
            for t_obj in ss["teams"]:
                if isinstance(t_obj, dict) and t_obj.get("id") and t_obj.get("name"):
                    team_lookup[str(t_obj["id"])] = str(t_obj["name"])

        raw_map = ev.get("mapName") or ss.get("mapName")
        curr_game_id = ev.get("gameId") or ev.get("game_id") or ss.get("currentGameId") or raw_obj.get("gameId")
        curr_round_num = ev.get("roundNumber") or ss.get("roundNumber")
        if isinstance(ss.get("games"), list) and ss["games"]:
            g_last = ss["games"][-1] if isinstance(ss["games"][-1], dict) else {}
            if not curr_game_id and g_last.get("id"):
                curr_game_id = g_last.get("id")
            if not raw_map:
                m_obj = g_last.get("map")
                raw_map = m_obj.get("name") if isinstance(m_obj, dict) else m_obj
            if not curr_round_num and isinstance(g_last.get("segments"), list) and g_last["segments"]:
                seg = g_last["segments"][-1]
                if isinstance(seg, dict):
                    curr_round_num = seg.get("sequenceNumber") or len(g_last["segments"])

        gid = str(curr_game_id or f"{series_id}_g1")
        if valid_set and gid not in valid_set:
            continue

        mname = _normalize_map(raw_map)
        corridors = MAP_SCHEMATICS[mname]["corridors"]

        t_id = str(actor_st.get("teamId") or actor.get("teamId") or "")
        t_name = str(
            ev.get("teamName")
            or actor_st.get("teamName")
            or actor.get("teamName")
            or team_lookup.get(t_id)
            or "Cloud9 VCT"
        ).strip()
        side = _normalize_side(ev.get("side") or actor_st.get("side") or actor.get("side"))

        item_str = str(
            ev.get("itemName")
            or target.get("name")
            or target_st.get("name")
            or ev.get("weaponName")
            or ""
        ).lower()
        op_seen = (
            ("operator" in item_str)
            or _has_operator_in_inventory(actor_st)
            or _has_operator_in_inventory(target_st)
            or _has_operator_in_inventory(ev.get("weapon"))
        )

        extracted_creds = _extract_credits_from_actor(actor, actor_st, ev)
        r_num = max(1, int(curr_round_num or 1))
        if extracted_creds is None:
            if r_num in (1, 13):
                creds = 800
            else:
                creds = 5100 if op_seen else 3900
        else:
            creds = extracted_creds

        if "operatorFielded" in ev:
            op_flag = int(bool(ev["operatorFielded"]))
        elif extracted_creds is not None and ev_type in ("round-started", "game-started-round", "round_telemetry"):
            op_flag = int(op_seen or (creds >= 4700 and side == "DEF" and (r_num % 2 == 1)))
        else:
            op_flag = int(op_seen or (extracted_creds is not None and creds >= 5200 and ev_type == "player-bought-item"))

        pos = (
            actor_st.get("position")
            if isinstance(actor_st.get("position"), dict)
            else (actor.get("position") if isinstance(actor.get("position"), dict) else {})
        )
        raw_x = ev.get("holdX") if ev.get("holdX") is not None else pos.get("x")
        raw_y = ev.get("holdY") if ev.get("holdY") is not None else pos.get("y")

        c0 = corridors[(r_num + len(t_name)) % len(corridors)]
        hx, hy = _normalize_xy_to_100(raw_x, raw_y, c0.anchor_xy)
        if raw_x is not None and raw_y is not None:
            c0 = min(corridors, key=lambda c: math.hypot(c.anchor_xy[0] - hx, c.anchor_xy[1] - hy))

        dx = c0.target_xy[0] - hx
        dy = c0.target_xy[1] - hy
        op_kill = int(
            bool(
                ev.get(
                    "openingKillByOp",
                    (ev_type == "player-killed-player" and op_seen) or (op_flag == 1 and ev_type != "player-bought-item"),
                )
            )
        )

        out.append(
            RoundTelemetry(
                series_id=series_id,
                game_id=gid,
                round_num=r_num,
                map_name=mname,
                team_name=t_name,
                tier="Game Changers" if "gc" in t_name.lower() or "white" in t_name.lower() else "VCT",
                side=side,
                round_phase="PISTOL" if creds <= 900 or r_num in (1, 13) else ("FULL_BUY" if creds >= 3900 else "ECO_FORCE"),
                sniper_credits=creds,
                team_mean_credits=float(ev.get("teamMeanCredits", creds)),
                loss_streak=int(ev.get("lossStreak", 0)),
                prev_op_survived=int(ev.get("prevOpSurvived", 0)),
                ult_orb_delta=int(ev.get("ultOrbDelta", 0)),
                score_diff=int(ev.get("scoreDiff", 0)),
                sniper_agent_aggro=0.76 if side == "DEF" else 0.64,
                operator_fielded=op_flag,
                hold_corridor_id=c0.corridor_id,
                hold_x=hx,
                hold_y=hy,
                hold_angle_deg=round(float(math.degrees(math.atan2(dy, dx))), 2),
                first_contact_sec=float(ev.get("firstContactSec", 11.2 if op_flag else 17.5)),
                opening_kill_by_op=op_kill if op_flag else 0,
            )
        )
    return out


def _deduplicate_and_sequence_rounds(raw_records: List[RoundTelemetry], top_k_teams: int = 8) -> List[RoundTelemetry]:
    if not raw_records:
        return []

    buckets: Dict[Tuple[str, str, int, str], List[RoundTelemetry]] = {}
    for r in raw_records:
        key = (r.series_id, r.game_id, r.round_num, r.team_name)
        buckets.setdefault(key, []).append(r)

    team_counts = Counter(r.team_name for r in raw_records)
    allowed_teams = {t for t, _ in team_counts.most_common(top_k_teams)} | set(TEAM_ARCHETYPES.keys())

    by_game_team: Dict[Tuple[str, str, str], List[Tuple[int, List[RoundTelemetry]]]] = {}
    for (sid, gid, rnum, tname), evs in buckets.items():
        mapped_team = tname if tname in allowed_teams else "Cloud9 VCT"
        by_game_team.setdefault((sid, gid, mapped_team), []).append((rnum, evs))

    deduped: List[RoundTelemetry] = []
    for (sid, gid, tname), round_list in sorted(by_game_team.items()):
        round_list.sort(key=lambda x: x[0])
        prev_op = 0
        streak = 0
        for rnum, evs in round_list:
            if rnum in (1, 13):
                prev_op = 0
                streak = 0
            max_creds = max(e.sniper_credits for e in evs)
            mean_creds = round(float(np.mean([e.team_mean_credits for e in evs])), 1)
            if rnum in (1, 13):
                max_creds = min(max_creds, 900)
                mean_creds = 800.0
            op_used = int(any(e.operator_fielded == 1 for e in evs))
            op_fk = int(op_used == 1 and any(e.opening_kill_by_op == 1 for e in evs))
            rep = next((e for e in evs if e.operator_fielded == 1), evs[0])
            phase = "PISTOL" if (rnum in (1, 13) or max_creds <= 900) else ("FULL_BUY" if mean_creds >= 3900 else "ECO_FORCE")

            deduped.append(
                RoundTelemetry(
                    series_id=sid,
                    game_id=gid,
                    round_num=rnum,
                    map_name=rep.map_name,
                    team_name=tname,
                    tier=rep.tier,
                    side=rep.side,
                    round_phase=phase,
                    sniper_credits=max_creds,
                    team_mean_credits=mean_creds,
                    loss_streak=evs[0].loss_streak if evs[0].loss_streak > 0 else streak,
                    prev_op_survived=evs[0].prev_op_survived if evs[0].prev_op_survived > 0 else prev_op,
                    ult_orb_delta=rep.ult_orb_delta,
                    score_diff=rep.score_diff,
                    sniper_agent_aggro=rep.sniper_agent_aggro,
                    operator_fielded=op_used,
                    hold_corridor_id=rep.hold_corridor_id,
                    hold_x=rep.hold_x,
                    hold_y=rep.hold_y,
                    hold_angle_deg=rep.hold_angle_deg,
                    first_contact_sec=rep.first_contact_sec,
                    opening_kill_by_op=op_fk,
                )
            )
            prev_op = int(op_used == 1 and (op_fk == 1 or max_creds >= 5400))
            streak = 0 if op_fk == 1 else min(4, streak + 1)

    return deduped


def ingest_grid_directory(
    grid_dir: Path,
    max_events: int = 180000,
    max_files: int = 180,
) -> Tuple[List[RoundTelemetry], Dict[str, object]]:
    valid_ids, dropped_invalid = load_valid_grid_game_ids(grid_dir)
    valid_set = set(valid_ids)
    candidate_feeds = sorted(
        fp
        for fp in grid_dir.rglob("*.jsonl*")
        if fp.is_file() and "lol" not in fp.as_posix().lower() and not is_git_lfs_pointer(fp)
    )
    raw_records: List[RoundTelemetry] = []
    parsed_events = 0
    files_read = 0

    for fp in candidate_feeds[:max_files]:
        files_read += 1
        m_sid = re.search(r"events_([A-Za-z0-9_-]+)_grid", fp.name)
        fb_sid = f"GRID_{m_sid.group(1)}" if m_sid else f"GRID_F{files_read:03d}"
        for line in _iter_jsonl_lines(fp):
            parsed_events += 1
            if parsed_events > max_events:
                break
            try:
                raw_obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(raw_obj, dict):
                raw_records.extend(parse_grid_envelope_line(raw_obj, valid_set, fallback_series_id=fb_sid))
        if parsed_events > max_events:
            break

    dedup_records = _deduplicate_and_sequence_rounds(raw_records)
    distinct_series = len({r.series_id for r in dedup_records})
    op_pos = sum(r.operator_fielded for r in dedup_records)

    meta = {
        "mode": "GRID_LOCAL_STARTER",
        "valid_games_count": len(valid_ids),
        "dropped_invalid_sessions": dropped_invalid,
        "candidate_feeds_found": len(candidate_feeds),
        "feeds_streamed": files_read,
        "raw_events_scanned": parsed_events,
        "parsed_records": len(dedup_records),
        "distinct_grid_series": distinct_series,
        "grid_operator_rounds": op_pos,
    }
    return dedup_records, meta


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
