"""Dual-Mode VALORANT Telemetry Ingestor v6.5.1: Authentic Stateful Official GRID (.jsonl.zst + meta/*.csv) Parser & VCT/GC Benchmark."""
from __future__ import annotations

from collections import Counter
import csv
import datetime as dt
import gzip
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
from typing import Dict, Iterable, List, Optional, Set, Tuple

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

AGENT_AGGRO_PRIORS: Dict[str, float] = {
    "jett": 0.86,
    "chamber": 0.85,
    "waylay": 0.83,
    "yoru": 0.81,
    "neon": 0.80,
    "raze": 0.78,
    "reyna": 0.77,
    "iso": 0.75,
    "phoenix": 0.72,
    "clove": 0.66,
    "omen": 0.60,
    "skye": 0.56,
    "kayo": 0.56,
    "kay/o": 0.56,
    "gekko": 0.55,
    "tejo": 0.55,
    "breach": 0.54,
    "fade": 0.52,
    "sova": 0.50,
    "astra": 0.46,
    "viper": 0.45,
    "harbor": 0.45,
    "brimstone": 0.44,
    "vyse": 0.42,
    "deadlock": 0.41,
    "sage": 0.40,
    "cypher": 0.39,
    "killjoy": 0.38,
}

OPERATOR_EXACT_TOKENS: Set[str] = {
    "operator",
    "item_operator",
    "weapon_operator",
    "heavysniper",
    "weapon_heavysniper",
    "a03b24d3-4319-996d-0f8c-94bbfba1dfc7",
}

FAST_LINE_KEYWORDS = (
    "started-round",
    "round-started",
    "ended-round",
    "won-round",
    "4700",
    "freezetime",
    "bought",
    "sold",
    "picked-up",
    "dropped",
    "equipped",
    "killed-player",
    "operator",
    "Operator",
    "heavysniper",
    "HeavySniper",
    "a03b24d3",
    "round_telemetry",
)


def is_git_lfs_pointer(feed_path: Path) -> bool:
    try:
        if not feed_path.is_file() or feed_path.stat().st_size >= 256:
            return False
        return b"git-lfs.github.com" in feed_path.read_bytes()[:96]
    except OSError:
        return False


def load_valid_grid_game_ids(grid_dir: Path) -> Tuple[List[str], int]:
    games_csv = grid_dir / "meta" / "games.csv"
    if not games_csv.is_file():
        found = list(grid_dir.rglob("games.csv"))
        if not found:
            return [], 0
        games_csv = found[0]
    valid_ids: List[str] = []
    dropped_invalid = 0
    with games_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sv = str(row.get("session_valid", "True")).strip().lower()
            gid = str(row.get("game_id") or row.get("id") or "").strip()
            if sv == "true" and gid:
                valid_ids.append(gid)
            elif gid:
                dropped_invalid += 1
    return valid_ids, dropped_invalid


def _load_grid_metadata_tables(grid_dir: Path) -> Tuple[Dict[str, dict], Set[str], Set[str]]:
    game_meta: Dict[str, dict] = {}
    val_series: Set[str] = set()
    c9_series: Set[str] = set()

    for s_csv in [grid_dir / "meta" / "series.csv", *grid_dir.rglob("series.csv")]:
        if s_csv.is_file():
            try:
                with s_csv.open("r", encoding="utf-8-sig", newline="") as fh:
                    for row in csv.DictReader(fh):
                        sid = str(row.get("series_id") or row.get("id") or "").strip()
                        title_str = str(row.get("title") or row.get("game") or row.get("title_name") or "").lower()
                        row_blob = " ".join(str(v) for v in row.values() if v).lower()
                        if sid:
                            if ("lol" not in title_str) and ("league" not in title_str):
                                val_series.add(sid)
                            if "cloud9" in row_blob or " c9 " in f" {row_blob} ":
                                c9_series.add(sid)
            except OSError:
                pass
            break

    for g_csv in [grid_dir / "meta" / "games.csv", *grid_dir.rglob("games.csv")]:
        if g_csv.is_file():
            try:
                with g_csv.open("r", encoding="utf-8-sig", newline="") as fh:
                    for row in csv.DictReader(fh):
                        gid = str(row.get("game_id") or row.get("id") or "").strip()
                        sid = str(row.get("series_id") or "").strip()
                        sv = str(row.get("session_valid", "True")).strip().lower()
                        title_str = str(row.get("title") or row.get("game") or "").lower()
                        if gid and sv == "true" and ("lol" not in title_str) and ("league" not in title_str):
                            game_meta[gid] = row
                            if sid:
                                val_series.add(sid)
            except OSError:
                pass
            break

    return game_meta, val_series, c9_series


def _iter_jsonl_lines(feed_path: Path, fast_filter: bool = False) -> Iterable[str]:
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
                        if line.strip() and (not fast_filter or any(k in line for k in FAST_LINE_KEYWORDS)):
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
                    if line.strip() and (not fast_filter or any(k in line for k in FAST_LINE_KEYWORDS)):
                        yield line
            finally:
                proc.stdout.close()
                proc.wait()
            return
    elif feed_path.suffix == ".gz":
        with gzip.open(feed_path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.strip() and (not fast_filter or any(k in line for k in FAST_LINE_KEYWORDS)):
                    yield line
    else:
        with feed_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.strip() and (not fast_filter or any(k in line for k in FAST_LINE_KEYWORDS)):
                    yield line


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


def _is_operator_string(val: object) -> bool:
    if not isinstance(val, str) or not val:
        return False
    low = val.strip().lower()
    if low in OPERATOR_EXACT_TOKENS:
        return True
    return ("operator" in low and "cooperator" not in low) or ("heavysniper" in low)


def _has_active_operator_in_inventory_or_target(obj: object, depth: int = 0) -> bool:
    """
    Universal recursive detector for active current-round Operator presence in `target` or `inventory`/`items`/`loadout`/`weapons`.
    Explicitly ignores cumulative `weaponKills` maps inside `state` so previous-round kills never leak into eco rounds!
    """
    if depth > 8 or obj is None:
        return False
    if isinstance(obj, str):
        return _is_operator_string(obj)
    if isinstance(obj, list):
        return any(_has_active_operator_in_inventory_or_target(x, depth + 1) for x in obj)
    if isinstance(obj, dict):
        # Skip cumulative career/game kill counters when checking current inventory
        for k, v in obj.items():
            if k in ("weaponKills", "killsByWeapon", "weaponDamage", "seriesState", "seriesStateDelta"):
                continue
            if k in ("id", "name", "itemName", "weaponName", "displayName", "slug", "code", "archetype") and _is_operator_string(v):
                cnt = obj.get("count", obj.get("quantity", 1))
                if not isinstance(cnt, (int, float)) or cnt > 0:
                    return True
            elif isinstance(v, (dict, list)) and _has_active_operator_in_inventory_or_target(v, depth + 1):
                return True
    return False


def _is_4700_operator_purchase_delta(actor: dict, target: dict) -> bool:
    """In VALORANT, Operator (4,700 cr) is the only single item costing >= 4,500 cr (Odin is 3,200 cr)."""
    t_st = target.get("state") if isinstance(target.get("state"), dict) else {}
    for src in (target, t_st):
        if isinstance(src, dict):
            for ck in ("cost", "price", "value"):
                cv = src.get(ck)
                if isinstance(cv, (int, float)) and 4500 <= float(cv) <= 5000:
                    return True
    std = actor.get("stateDelta") if isinstance(actor.get("stateDelta"), dict) else {}
    std_g = std.get("game") if isinstance(std.get("game"), dict) else {}
    for d_src in (std_g, std):
        if isinstance(d_src, dict):
            dm = d_src.get("money", d_src.get("credits"))
            if isinstance(dm, (int, float)) and -5000 <= float(dm) <= -4500:
                return True
            dl = d_src.get("loadoutValue")
            if isinstance(dl, (int, float)) and 4500 <= float(dl) <= 5000:
                return True
    return False


def _extract_operator_kill_count_and_delta(actor: dict) -> Tuple[Optional[int], bool]:
    """
    Returns `(cumulative_op_kills_in_state, has_positive_op_kill_in_stateDelta)`.
    """
    cum_kills: Optional[int] = None
    delta_hit = False

    std = actor.get("stateDelta") if isinstance(actor.get("stateDelta"), dict) else {}
    for d_root in (std, std.get("game") if isinstance(std.get("game"), dict) else {}):
        if isinstance(d_root, dict):
            for wk_k in ("weaponKills", "killsByWeapon", "weaponDamage"):
                wk = d_root.get(wk_k)
                if isinstance(wk, dict):
                    for k, cnt in wk.items():
                        if _is_operator_string(k) and isinstance(cnt, (int, float)) and cnt > 0:
                            delta_hit = True

    st = actor.get("state") if isinstance(actor.get("state"), dict) else {}
    for s_root in (st, st.get("game") if isinstance(st.get("game"), dict) else {}):
        if isinstance(s_root, dict):
            wk = s_root.get("weaponKills") or s_root.get("killsByWeapon")
            if isinstance(wk, dict):
                for k, cnt in wk.items():
                    if _is_operator_string(k) and isinstance(cnt, (int, float)):
                        cum_kills = int(cnt)
    return cum_kills, delta_hit


def _extract_player_money_and_networth(p_obj: dict) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """
    Extracts individual PLAYER `(money, loadout_value, net_worth)` strictly bounded to VALORANT player limits
    (`money in [0, 9000]`). Never reads from `type == 'team'` objects!
    """
    if str(p_obj.get("type", "")).lower() == "team":
        return None, None, None

    st = p_obj.get("state") if isinstance(p_obj.get("state"), dict) else {}
    std = p_obj.get("stateDelta") if isinstance(p_obj.get("stateDelta"), dict) else {}
    st_g = st.get("game") if isinstance(st.get("game"), dict) else {}
    std_g = std.get("game") if isinstance(std.get("game"), dict) else {}
    p_g = p_obj.get("game") if isinstance(p_obj.get("game"), dict) else {}

    money: Optional[int] = None
    loadout: Optional[int] = None
    networth: Optional[int] = None

    for src in (st_g, st, p_g, p_obj, std_g, std):
        if not isinstance(src, dict):
            continue
        if money is None:
            for mk in ("sniperCredits", "money", "credits", "cash"):
                v = src.get(mk)
                if isinstance(v, (int, float)) and 0 <= float(v) <= 9000:
                    money = int(v)
                    break
        if loadout is None:
            v_l = src.get("loadoutValue")
            if isinstance(v_l, (int, float)) and 0 <= float(v_l) <= 10000:
                loadout = int(v_l)
        if networth is None:
            v_n = src.get("netWorth")
            if isinstance(v_n, (int, float)) and 0 <= float(v_n) <= 15000:
                networth = int(v_n)

    if networth is None and money is not None and loadout is not None:
        networth = money + loadout
    return money, loadout, networth


def _extract_agent_aggro(p_obj: dict) -> Optional[float]:
    st = p_obj.get("state") if isinstance(p_obj.get("state"), dict) else p_obj
    st_g = st.get("game") if isinstance(st.get("game"), dict) else {}
    for src in (st, st_g, p_obj):
        if not isinstance(src, dict):
            continue
        ch = src.get("character") or src.get("agent")
        ch_name = (ch.get("name") or ch.get("id")) if isinstance(ch, dict) else ch
        if isinstance(ch_name, str) and ch_name.strip():
            low = ch_name.strip().lower()
            for ag_key, sc in AGENT_AGGRO_PRIORS.items():
                if ag_key in low:
                    return sc
    return None


def _extract_xy(p_obj: dict, ev: dict) -> Tuple[Optional[float], Optional[float]]:
    if isinstance(ev.get("holdX"), (int, float)) and isinstance(ev.get("holdY"), (int, float)):
        return float(ev["holdX"]), float(ev["holdY"])
    st = p_obj.get("state") if isinstance(p_obj.get("state"), dict) else {}
    st_g = st.get("game") if isinstance(st.get("game"), dict) else {}
    for src in (st_g, st, p_obj):
        pos = src.get("position") if isinstance(src, dict) else None
        if isinstance(pos, dict) and isinstance(pos.get("x"), (int, float)) and isinstance(pos.get("y"), (int, float)):
            return float(pos["x"]), float(pos["y"])
    return None, None


def _normalize_xy_to_100(raw_x: Optional[float], raw_y: Optional[float], default_xy: Tuple[float, float]) -> Tuple[float, float]:
    if raw_x is not None and raw_y is not None:
        if 0.0 <= raw_x <= 100.0 and 0.0 <= raw_y <= 100.0:
            return round(float(np.clip(raw_x, 3.0, 97.0)), 2), round(float(np.clip(raw_y, 3.0, 97.0)), 2)
        nx = 50.0 + 36.0 * math.tanh(raw_x / 4500.0)
        ny = 50.0 + 36.0 * math.tanh(raw_y / 4500.0)
        return round(float(np.clip(nx, 3.0, 97.0)), 2), round(float(np.clip(ny, 3.0, 97.0)), 2)
    return default_xy


def _parse_iso_ts(ts_raw: object) -> Optional[float]:
    if not isinstance(ts_raw, str) or len(ts_raw) < 19:
        return None
    try:
        return dt.datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def parse_grid_envelope_line(
    raw_obj: Dict[str, object],
    valid_set: set,
    fallback_series_id: str = "grid_s1",
) -> List[RoundTelemetry]:
    out: List[RoundTelemetry] = []
    series_id = str(raw_obj.get("seriesId") or raw_obj.get("series_id") or fallback_series_id)
    top_ss = raw_obj.get("seriesState") if isinstance(raw_obj.get("seriesState"), dict) else {}
    sub_events = raw_obj.get("events") if isinstance(raw_obj.get("events"), list) else [raw_obj]

    for ev in sub_events:
        if not isinstance(ev, dict):
            continue
        ev_type = str(ev.get("type") or ev.get("action") or "")
        actor = ev.get("actor") if isinstance(ev.get("actor"), dict) else {}
        if str(actor.get("type", "")).lower() == "team":
            continue
        if not any(
            k in ev_type
            for k in ("round-started", "bought-item", "picked-up-item", "freezetime", "round_telemetry", "started-round", "killed-player")
        ):
            continue

        actor_st = actor.get("state") if isinstance(actor.get("state"), dict) else {}
        target = ev.get("target") if isinstance(ev.get("target"), dict) else {}
        ss = ev.get("seriesState") if isinstance(ev.get("seriesState"), dict) else top_ss

        raw_map = ev.get("mapName") or ss.get("mapName")
        curr_game_id = ev.get("gameId") or ev.get("game_id") or ss.get("currentGameId") or raw_obj.get("gameId")
        curr_round_num = ev.get("roundNumber") or ss.get("roundNumber")
        if isinstance(ss.get("games"), list) and ss["games"]:
            g_last = ss["games"][-1] if isinstance(ss["games"][-1], dict) else {}
            curr_game_id = curr_game_id or g_last.get("id")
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
        t_name = str(ev.get("teamName") or actor_st.get("teamName") or actor.get("teamName") or "Cloud9 VCT").strip()
        side = _normalize_side(ev.get("side") or actor_st.get("side") or actor.get("side"))
        r_num = max(1, int(curr_round_num or 1))

        _, delta_op_kill = _extract_operator_kill_count_and_delta(actor)
        op_seen = (
            _has_active_operator_in_inventory_or_target(target)
            or _has_active_operator_in_inventory_or_target(actor)
            or delta_op_kill
            or _is_operator_string(ev.get("itemName"))
            or _is_operator_string(ev.get("weaponName"))
            or _has_active_operator_in_inventory_or_target(ev.get("weapon"))
        )
        money, _, networth = _extract_player_money_and_networth(actor)
        if isinstance(ev.get("sniperCredits"), (int, float)):
            creds = int(np.clip(float(ev["sniperCredits"]), 0, 9000))
        elif r_num in (1, 13):
            creds = 800
        elif networth is not None and ("bought" in ev_type or "freezetime" in ev_type or "killed" in ev_type):
            creds = int(np.clip(networth, 800, 9000))
        elif money is not None:
            creds = int(np.clip(money + (4700 if (op_seen and "bought" in ev_type and money < 4300) else 0), 800, 9000))
        else:
            creds = 5100 if op_seen else 3900

        op_flag = int(bool(ev["operatorFielded"])) if "operatorFielded" in ev else int(op_seen)
        raw_x, raw_y = _extract_xy(actor, ev)
        c0 = corridors[(r_num + len(t_name)) % len(corridors)]
        hx, hy = _normalize_xy_to_100(raw_x, raw_y, c0.anchor_xy)
        if raw_x is not None and raw_y is not None:
            c0 = min(corridors, key=lambda c: math.hypot(c.anchor_xy[0] - hx, c.anchor_xy[1] - hy))
        dx, dy = c0.target_xy[0] - hx, c0.target_xy[1] - hy
        aggro = _extract_agent_aggro(actor) or (0.74 if side == "DEF" else 0.62)

        out.append(
            RoundTelemetry(
                series_id=series_id,
                game_id=gid,
                round_num=r_num,
                map_name=mname,
                team_name=t_name,
                tier="Game Changers" if ("gc" in t_name.lower() or "white" in t_name.lower()) else "VCT",
                side=side,
                round_phase="PISTOL" if (creds <= 900 or r_num in (1, 13)) else ("FULL_BUY" if creds >= 3900 else "ECO_FORCE"),
                sniper_credits=creds,
                team_mean_credits=float(np.clip(float(ev.get("teamMeanCredits", creds)), 800.0, 9000.0)),
                loss_streak=int(ev.get("lossStreak", 0)),
                prev_op_survived=int(ev.get("prevOpSurvived", 0)),
                ult_orb_delta=int(ev.get("ultOrbDelta", 0)),
                score_diff=int(ev.get("scoreDiff", 0)),
                sniper_agent_aggro=round(float(aggro), 3),
                operator_fielded=op_flag,
                hold_corridor_id=c0.corridor_id,
                hold_x=hx,
                hold_y=hy,
                hold_angle_deg=round(float(math.degrees(math.atan2(dy, dx))), 2),
                first_contact_sec=float(ev.get("firstContactSec", 11.2 if op_flag else 17.5)),
                opening_kill_by_op=int(bool(ev.get("openingKillByOp", "killed-player" in ev_type and op_seen))) if op_flag else 0,
            )
        )
    return out


def _ingest_single_series_stateful(
    fp: Path,
    fallback_sid: str,
    valid_set: Set[str],
    game_meta: Dict[str, dict],
    diag_types: Counter,
    diag_items: Counter,
    max_lines: int = 120000,
) -> List[RoundTelemetry]:
    team_names: Dict[str, str] = {}
    player_team: Dict[str, str] = {}
    player_aggro: Dict[str, float] = {}
    prev_cum_op_kills: Dict[Tuple[str, str], int] = {}  # (gid, pid) -> cumulative op kills

    curr_gid = ""
    curr_map = "Ascent"
    curr_rnum = 0
    round_start_ts: Optional[float] = None

    r_data: Dict[Tuple[str, int, str], dict] = {}
    first_kill_seen: Set[Tuple[str, int]] = set()
    dead_players_in_round: Dict[Tuple[str, int], Set[str]] = {}
    round_winner_tid: Dict[Tuple[str, int], str] = {}

    def ensure_cell(gid: str, rnum: int, tid: str) -> dict:
        key = (gid, rnum, tid)
        if key not in r_data:
            r_data[key] = {
                "map": curr_map,
                "side": "DEF",
                "pre_money": {},
                "net_worth": {},
                "loadout": {},
                "op_players": set(),
                "op_fk": 0,
                "first_contact_sec": None,
                "op_xy": None,
                "op_target_xy": None,
            }
        return r_data[key]

    def harvest_teams_tree(teams_list: list, gid: str, rnum: int, is_round_start: bool) -> None:
        for t_obj in teams_list:
            if not isinstance(t_obj, dict):
                continue
            tid = str(t_obj.get("id") or t_obj.get("teamId") or "").strip()
            tname = str(t_obj.get("name") or t_obj.get("teamName") or "").strip()
            if tid and tname:
                team_names[tid] = tname
            elif tname and not tid:
                tid = tname
                team_names[tid] = tname
            if not tid:
                continue

            if rnum >= 1 and gid:
                cell = ensure_cell(gid, rnum, tid)
                if t_obj.get("side"):
                    cell["side"] = _normalize_side(t_obj.get("side"))
                if t_obj.get("won") is True:
                    round_winner_tid[(gid, rnum)] = tid

            players = t_obj.get("players")
            if isinstance(players, list):
                for p in players:
                    if not isinstance(p, dict):
                        continue
                    pid = str(p.get("id") or "").strip()
                    if not pid:
                        continue
                    player_team[pid] = tid
                    ag = _extract_agent_aggro(p)
                    if ag is not None:
                        player_aggro[pid] = ag
                    if rnum >= 1 and gid:
                        cell = ensure_cell(gid, rnum, tid)
                        m_val, l_val, nw_val = _extract_player_money_and_networth(p)
                        if m_val is not None and (is_round_start or pid not in cell["pre_money"]):
                            cell["pre_money"][pid] = m_val
                        if nw_val is not None:
                            cell["net_worth"][pid] = max(cell["net_worth"].get(pid, 0), nw_val)
                        if l_val is not None:
                            cell["loadout"][pid] = max(cell["loadout"].get(pid, 0), l_val)
                        if _has_active_operator_in_inventory_or_target(p):
                            cell["op_players"].add(pid)
                            diag_items["inventory_operator"] += 1
                        if p.get("alive") is False:
                            dead_players_in_round.setdefault((gid, rnum), set()).add(pid)

    series_id = fallback_sid
    lines_seen = 0
    for line in _iter_jsonl_lines(fp, fast_filter=True):
        lines_seen += 1
        if lines_seen > max_lines:
            break
        try:
            raw_obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(raw_obj, dict):
            continue

        if raw_obj.get("seriesId") or raw_obj.get("series_id"):
            raw_sid = str(raw_obj.get("seriesId") or raw_obj.get("series_id"))
            series_id = raw_sid if raw_sid.startswith("GRID_") else f"GRID_{raw_sid}"

        ts_sec = _parse_iso_ts(raw_obj.get("occurredAt"))
        top_ss = raw_obj.get("seriesState") if isinstance(raw_obj.get("seriesState"), dict) else {}
        top_ssd = raw_obj.get("seriesStateDelta") if isinstance(raw_obj.get("seriesStateDelta"), dict) else {}
        sub_events = raw_obj.get("events") if isinstance(raw_obj.get("events"), list) else [raw_obj]

        for ev in sub_events:
            if not isinstance(ev, dict):
                continue
            ev_type = str(ev.get("type") or ev.get("action") or "").strip()
            if ev_type:
                diag_types[ev_type] += 1

            ss = ev.get("seriesState") if isinstance(ev.get("seriesState"), dict) else top_ss
            ssd = ev.get("seriesStateDelta") if isinstance(ev.get("seriesStateDelta"), dict) else top_ssd

            target = ev.get("target") if isinstance(ev.get("target"), dict) else {}
            actor = ev.get("actor") if isinstance(ev.get("actor"), dict) else {}

            # 1) First update curr_gid, curr_map, and curr_rnum from ev, target, and seriesState headers BEFORE harvesting teams
            if ev.get("gameId") or ev.get("game_id"):
                curr_gid = str(ev.get("gameId") or ev.get("game_id"))
            if isinstance(ev.get("roundNumber"), int) and ev["roundNumber"] >= 1:
                curr_rnum = int(ev["roundNumber"])
            if str(target.get("type", "")).lower() in ("round", "segment"):
                t_st = target.get("state") if isinstance(target.get("state"), dict) else {}
                if isinstance(t_st.get("sequenceNumber"), int) and t_st["sequenceNumber"] >= 1:
                    curr_rnum = int(t_st["sequenceNumber"])
                else:
                    m_rn = re.search(r"(\d+)", str(target.get("id") or ""))
                    if m_rn:
                        curr_rnum = int(m_rn.group(1))

            for s_root in (ss, ssd):
                if isinstance(s_root.get("teams"), list):
                    for t0 in s_root["teams"]:
                        if isinstance(t0, dict) and t0.get("id") and t0.get("name"):
                            team_names[str(t0["id"])] = str(t0["name"])
                if isinstance(s_root.get("games"), list) and s_root["games"]:
                    g_obj = s_root["games"][-1]
                    if isinstance(g_obj, dict):
                        if g_obj.get("id"):
                            curr_gid = str(g_obj["id"])
                        m_obj = g_obj.get("map")
                        raw_m = m_obj.get("name") if isinstance(m_obj, dict) else m_obj
                        if raw_m:
                            curr_map = _normalize_map(raw_m)
                        segs = g_obj.get("segments")
                        if isinstance(segs, list) and segs:
                            seg = segs[-1]
                            if isinstance(seg, dict):
                                seq_n = seg.get("sequenceNumber")
                                seg_id = str(seg.get("id") or "")
                                if isinstance(seq_n, int) and seq_n >= 1:
                                    curr_rnum = seq_n
                                elif seg_id.startswith("round-"):
                                    m_rn = re.search(r"round-(\d+)", seg_id)
                                    if m_rn:
                                        curr_rnum = int(m_rn.group(1))

            if curr_gid and curr_gid in game_meta and game_meta[curr_gid].get("map_name"):
                curr_map = _normalize_map(game_meta[curr_gid]["map_name"])
            if ev.get("mapName"):
                curr_map = _normalize_map(ev["mapName"])

            # 2) Now harvest team/player snapshots using the resolved curr_gid & curr_rnum
            if str(target.get("type", "")).lower() in ("round", "segment"):
                t_st = target.get("state") if isinstance(target.get("state"), dict) else {}
                if isinstance(t_st.get("teams"), list) and curr_gid and curr_rnum >= 1:
                    harvest_teams_tree(t_st["teams"], curr_gid, curr_rnum, is_round_start=True)
            for s_root in (ss, ssd):
                if isinstance(s_root.get("games"), list) and s_root["games"]:
                    g_obj = s_root["games"][-1]
                    if isinstance(g_obj, dict):
                        segs = g_obj.get("segments")
                        if isinstance(segs, list) and segs and isinstance(segs[-1], dict):
                            if isinstance(segs[-1].get("teams"), list) and curr_gid and curr_rnum >= 1:
                                harvest_teams_tree(segs[-1]["teams"], curr_gid, curr_rnum, is_round_start=("started-round" in ev_type))
                        if isinstance(g_obj.get("teams"), list) and curr_gid and curr_rnum >= 1:
                            harvest_teams_tree(g_obj["teams"], curr_gid, curr_rnum, is_round_start=("started-round" in ev_type))

            if "started-round" in ev_type or ev_type == "round-started" or "freezetime" in ev_type:
                if ts_sec is not None:
                    round_start_ts = ts_sec

            if not curr_gid:
                curr_gid = f"{series_id}_g1"
            if valid_set and curr_gid not in valid_set:
                continue
            if curr_rnum < 1:
                curr_rnum = 1

            a_type = str(actor.get("type") or "").lower()
            a_st = actor.get("state") if isinstance(actor.get("state"), dict) else {}

            if a_type == "team" or "team-won-round" in ev_type:
                tid = str(actor.get("id") or a_st.get("id") or a_st.get("teamId") or "").strip()
                tname = str(a_st.get("name") or actor.get("name") or ev.get("teamName") or "").strip()
                if tid and tname:
                    team_names[tid] = tname
                if "won-round" in ev_type and tid:
                    round_winner_tid[(curr_gid, curr_rnum)] = tid
                continue

            pid = str(actor.get("id") or a_st.get("id") or "p0").strip()
            tid = str(a_st.get("teamId") or actor.get("teamId") or player_team.get(pid) or "").strip()
            tname = str(ev.get("teamName") or a_st.get("teamName") or actor.get("teamName") or team_names.get(tid) or "").strip()
            if not tid and tname:
                tid = tname
            if tid and tname:
                team_names[tid] = tname
            if not tid:
                continue
            player_team[pid] = tid

            ag = _extract_agent_aggro(actor)
            if ag is not None:
                player_aggro[pid] = ag

            cell = ensure_cell(curr_gid, curr_rnum, tid)
            cell["map"] = curr_map
            if a_st.get("side") or actor.get("side") or ev.get("side"):
                cell["side"] = _normalize_side(a_st.get("side") or actor.get("side") or ev.get("side"))

            m_val, l_val, nw_val = _extract_player_money_and_networth(actor)
            is_pre_buy_ev = ("started-round" in ev_type or ev_type in ("round-started", "round_telemetry"))
            if m_val is not None and (is_pre_buy_ev or pid not in cell["pre_money"]):
                if "bought" in ev_type and nw_val is not None and nw_val >= m_val:
                    cell["pre_money"][pid] = min(9000, nw_val)
                else:
                    cell["pre_money"][pid] = m_val
            if nw_val is not None:
                cell["net_worth"][pid] = max(cell["net_worth"].get(pid, 0), nw_val)
            if l_val is not None:
                cell["loadout"][pid] = max(cell["loadout"].get(pid, 0), l_val)

            # Check cumulative & delta Operator kill counter increase
            cum_op_k, delta_op_k = _extract_operator_kill_count_and_delta(actor)
            op_kill_increased = False
            if cum_op_k is not None:
                prev_k = prev_cum_op_kills.get((curr_gid, pid), 0)
                if cum_op_k > prev_k:
                    op_kill_increased = True
                prev_cum_op_kills[(curr_gid, pid)] = cum_op_k

            if "bought" in ev_type or "picked-up" in ev_type or "equipped" in ev_type:
                t_st_i = target.get("state") if isinstance(target.get("state"), dict) else {}
                it_id = str(target.get("id") or target.get("name") or t_st_i.get("name") or t_st_i.get("id") or "").strip().lower()
                if it_id:
                    diag_items[it_id] += 1
                if _has_active_operator_in_inventory_or_target(target) or _has_active_operator_in_inventory_or_target(actor) or ("bought" in ev_type and _is_4700_operator_purchase_delta(actor, target)):
                    cell["op_players"].add(pid)
                    diag_items["bought_or_equipped_operator"] += 1
            elif "sold" in ev_type and _has_active_operator_in_inventory_or_target(target):
                cell["op_players"].discard(pid)
            elif (
                _has_active_operator_in_inventory_or_target(actor)
                or _has_active_operator_in_inventory_or_target(ev.get("weapon"))
                or _is_operator_string(ev.get("itemName"))
            ):
                cell["op_players"].add(pid)

            if "killed-player" in ev_type:
                t_st_v = target.get("state") if isinstance(target.get("state"), dict) else {}
                vic_pid = str(target.get("id") or t_st_v.get("id") or "").strip()
                if vic_pid:
                    dead_players_in_round.setdefault((curr_gid, curr_rnum), set()).add(vic_pid)

                op_kill_now = (
                    delta_op_k
                    or op_kill_increased
                    or (pid in cell["op_players"] and _has_active_operator_in_inventory_or_target(actor))
                    or _has_active_operator_in_inventory_or_target(ev.get("weapon"))
                    or _is_operator_string(ev.get("weaponName"))
                )
                if op_kill_now:
                    cell["op_players"].add(pid)
                    diag_items["kill_with_operator"] += 1
                    kx, ky = _extract_xy(actor, ev)
                    vx, vy = _extract_xy(target, {})
                    if kx is not None and ky is not None and cell["op_xy"] is None:
                        cell["op_xy"] = (kx, ky)
                        if vx is not None and vy is not None:
                            cell["op_target_xy"] = (vx, vy)

                rk_key = (curr_gid, curr_rnum)
                if rk_key not in first_kill_seen:
                    first_kill_seen.add(rk_key)
                    if ts_sec is not None and round_start_ts is not None and ts_sec >= round_start_ts:
                        cell["first_contact_sec"] = float(np.clip(ts_sec - round_start_ts, 2.5, 65.0))
                    if op_kill_now:
                        cell["op_fk"] = 1

            if ev.get("operatorFielded") is True or ev.get("operatorFielded") == 1:
                cell["op_players"].add(pid)
                if ev.get("openingKillByOp"):
                    cell["op_fk"] = 1

    by_gt: Dict[Tuple[str, str], List[Tuple[int, dict]]] = {}
    for (gid, rnum, tid), cell in r_data.items():
        if not cell["pre_money"] and not cell["net_worth"] and not cell["op_players"]:
            continue
        by_gt.setdefault((gid, tid), []).append((rnum, cell))

    out_records: List[RoundTelemetry] = []
    game_scores: Dict[Tuple[str, int, str], int] = {}
    for gid in sorted({gid for gid, _ in by_gt}):
        tids_in_g = sorted({tid for g2, tid in by_gt if g2 == gid})
        running = {t: 0 for t in tids_in_g}
        max_r = max((rn for (g2, rn, _) in r_data if g2 == gid), default=0)
        for rn in range(1, max_r + 1):
            for t in tids_in_g:
                game_scores[(gid, rn, t)] = running[t] - max([running[o] for o in tids_in_g if o != t] or [0])
            w_tid = round_winner_tid.get((gid, rn))
            if w_tid in running:
                running[w_tid] += 1

    for (gid, tid), rlist in sorted(by_gt.items()):
        rlist.sort(key=lambda x: x[0])
        tname = team_names.get(tid, tid) or "Cloud9 VCT"
        prev_op_survived = 0
        prev_non_op_saved_gun: Dict[str, int] = {}
        loss_streak = 0

        for rnum, cell in rlist:
            if rnum in (1, 13):
                prev_op_survived = 0
                prev_non_op_saved_gun.clear()
                loss_streak = 0

            p_budgets: Dict[str, int] = {}
            all_pids = set(cell["pre_money"]) | set(cell["net_worth"]) | set(cell["op_players"])
            for pid in all_pids:
                if rnum in (1, 13):
                    p_budgets[pid] = 800
                elif pid in cell["pre_money"] and pid not in cell["net_worth"]:
                    p_budgets[pid] = int(np.clip(cell["pre_money"][pid], 800, 9000))
                else:
                    nw = cell["net_worth"].get(pid, cell["pre_money"].get(pid, 3900))
                    saved_deduct = prev_non_op_saved_gun.get(pid, 0)
                    pm = cell["pre_money"].get(pid)
                    est = pm if (pm is not None and pm >= nw - saved_deduct - 200) else max(800, nw - saved_deduct)
                    p_budgets[pid] = int(np.clip(est, 800, 9000))

            if not p_budgets:
                sniper_creds = 800 if rnum in (1, 13) else 3900
                team_mean = float(sniper_creds)
                aggro_val = 0.68
            else:
                ranked_pids = sorted(
                    p_budgets.keys(),
                    key=lambda p: (1 if player_aggro.get(p, 0.55) >= 0.74 else 0, p_budgets[p]),
                    reverse=True,
                )
                sniper_pid = ranked_pids[0]
                sniper_creds = max(p_budgets[sniper_pid], max(p_budgets.values()))
                if rnum in (1, 13):
                    sniper_creds = 800
                team_mean = round(float(np.mean(list(p_budgets.values()))), 1)
                aggro_val = round(float(max((player_aggro.get(p, 0.58) for p in all_pids), default=0.62)), 3)

            op_used = int(len(cell["op_players"]) > 0)
            op_fk = int(op_used == 1 and cell["op_fk"] == 1)
            mname = cell["map"]
            corridors = MAP_SCHEMATICS[mname]["corridors"]
            c0 = corridors[(rnum + len(tname)) % len(corridors)]
            if cell["op_xy"] is not None:
                hx, hy = _normalize_xy_to_100(cell["op_xy"][0], cell["op_xy"][1], c0.anchor_xy)
                c0 = min(corridors, key=lambda c: math.hypot(c.anchor_xy[0] - hx, c.anchor_xy[1] - hy))
                if cell["op_target_xy"] is not None:
                    tx, ty = _normalize_xy_to_100(cell["op_target_xy"][0], cell["op_target_xy"][1], c0.target_xy)
                    dx, dy = tx - hx, ty - hy
                else:
                    dx, dy = c0.target_xy[0] - hx, c0.target_xy[1] - hy
            else:
                hx, hy = c0.anchor_xy
                dx, dy = c0.target_xy[0] - hx, c0.target_xy[1] - hy

            phase = "PISTOL" if (rnum in (1, 13) or sniper_creds <= 900) else ("FULL_BUY" if team_mean >= 3900 else "ECO_FORCE")
            contact_sec = round(float(cell["first_contact_sec"] or (11.4 if op_used else 17.8)), 2)
            s_diff = int(game_scores.get((gid, rnum, tid), 0))

            out_records.append(
                RoundTelemetry(
                    series_id=series_id,
                    game_id=gid,
                    round_num=rnum,
                    map_name=mname,
                    team_name=tname,
                    tier="Game Changers" if ("gc" in tname.lower() or "white" in tname.lower()) else "VCT",
                    side=cell["side"],
                    round_phase=phase,
                    sniper_credits=int(sniper_creds),
                    team_mean_credits=team_mean,
                    loss_streak=loss_streak,
                    prev_op_survived=prev_op_survived,
                    ult_orb_delta=0,
                    score_diff=s_diff,
                    sniper_agent_aggro=aggro_val,
                    operator_fielded=op_used,
                    hold_corridor_id=c0.corridor_id,
                    hold_x=hx,
                    hold_y=hy,
                    hold_angle_deg=round(float(math.degrees(math.atan2(dy, dx))), 2),
                    first_contact_sec=contact_sec,
                    opening_kill_by_op=op_fk,
                )
            )

            dead_now = dead_players_in_round.get((gid, rnum), set())
            prev_op_survived = int(op_used == 1 and any(op_p not in dead_now for op_p in cell["op_players"]))
            prev_non_op_saved_gun = {
                p: min(2900, cell["loadout"].get(p, 0))
                for p in all_pids
                if (p not in dead_now) and (p not in cell["op_players"]) and cell["loadout"].get(p, 0) >= 2000
            }
            w_tid = round_winner_tid.get((gid, rnum))
            if w_tid:
                loss_streak = 0 if w_tid == tid else min(4, loss_streak + 1)
            else:
                loss_streak = 0 if op_fk == 1 else min(4, loss_streak + 1)

    return out_records


def ingest_grid_directory(
    grid_dir: Path,
    max_files: int = 160,
    top_k_teams: int = 8,
) -> Tuple[List[RoundTelemetry], Dict[str, object]]:
    valid_ids, dropped_invalid = load_valid_grid_game_ids(grid_dir)
    valid_set = set(valid_ids)
    game_meta, val_series_ids, c9_series_ids = _load_grid_metadata_tables(grid_dir)

    all_feeds = [
        fp
        for fp in grid_dir.rglob("*.jsonl*")
        if fp.is_file() and "lol" not in fp.as_posix().lower() and not is_git_lfs_pointer(fp)
    ]

    def _feed_sort_key(fp: Path) -> Tuple[int, int, str]:
        m_s = re.search(r"events_([A-Za-z0-9_-]+)_grid", fp.name)
        sid_raw = m_s.group(1) if m_s else ""
        is_c9 = 0 if sid_raw in c9_series_ids else 1
        is_val = 0 if (not val_series_ids or sid_raw in val_series_ids) else 1
        return (is_c9, is_val, fp.name)

    all_feeds.sort(key=_feed_sort_key)
    if val_series_ids:
        filtered_val = [
            fp for fp in all_feeds
            if (not re.search(r"events_([A-Za-z0-9_-]+)_grid", fp.name))
            or (re.search(r"events_([A-Za-z0-9_-]+)_grid", fp.name).group(1) in val_series_ids)
        ]
        if filtered_val:
            all_feeds = filtered_val

    diag_types: Counter = Counter()
    diag_items: Counter = Counter()
    raw_records: List[RoundTelemetry] = []
    files_read = 0

    for fp in all_feeds[:max_files]:
        files_read += 1
        m_sid = re.search(r"events_([A-Za-z0-9_-]+)_grid", fp.name)
        fb_sid = f"GRID_{m_sid.group(1)}" if m_sid else f"GRID_F{files_read:03d}"
        raw_records.extend(
            _ingest_single_series_stateful(fp, fb_sid, valid_set, game_meta, diag_types, diag_items)
        )

    if raw_records:
        t_counts = Counter(r.team_name for r in raw_records)
        c9_teams = [t for t in t_counts if "cloud9" in t.lower() or t.lower().startswith("c9")]
        top_teams = set(c9_teams + [t for t, _ in t_counts.most_common(top_k_teams)])
        fallback_team = c9_teams[0] if c9_teams else t_counts.most_common(1)[0][0]
        for idx, r in enumerate(raw_records):
            if r.team_name not in top_teams:
                raw_records[idx] = RoundTelemetry(**{**r.__dict__, "team_name": fallback_team})

    distinct_series = len({r.series_id for r in raw_records})
    op_pos = sum(r.operator_fielded for r in raw_records)
    team_dist = dict(Counter(r.team_name for r in raw_records).most_common(10))

    meta = {
        "mode": "GRID_LOCAL_STARTER",
        "valid_games_count": len(valid_ids),
        "dropped_invalid_sessions": dropped_invalid,
        "candidate_feeds_found": len(all_feeds),
        "feeds_streamed": files_read,
        "parsed_records": len(raw_records),
        "distinct_grid_series": distinct_series,
        "grid_operator_rounds": op_pos,
        "grid_operator_rate": round(op_pos / max(1, len(raw_records)), 4),
        "top_teams_round_counts": team_dist,
        "top_event_types_seen": dict(diag_types.most_common(8)),
        "top_items_seen": dict(diag_items.most_common(10)),
    }
    return raw_records, meta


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
