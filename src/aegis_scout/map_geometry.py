"""Normalized [0, 100] x [0, 100] VALORANT tactical schematics, sightlines, pro cross-utility, and execute splits."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class SightlineCorridor:
    corridor_id: str
    callout_from: str
    callout_to: str
    anchor_xy: Tuple[float, float]
    target_xy: Tuple[float, float]
    base_lethality: float


@dataclass(frozen=True)
class UtilityCandidate:
    util_id: str
    name: str
    util_type: str
    agent_archetype: str
    center_xy: Tuple[float, float]
    effect_radius: float
    exec_timestamp_sec: int
    cost_credits: int


@dataclass(frozen=True)
class ExecuteVector:
    vector_id: str
    name: str
    target_site: str
    contested_corridors: Tuple[str, ...]
    pivot_route_on_recon_hit: str
    fast_commit_on_recon_clear: str


MAP_SCHEMATICS: Dict[str, Dict[str, object]] = {
    "Ascent": {
        "sites": {"A Site": (78.0, 24.0), "Mid Courtyard": (50.0, 50.0), "B Site": (20.0, 26.0)},
        "corridors": [
            SightlineCorridor("ASC_MID_ARCH", "Def Mid Arch", "Top Mid / Catwalk", (52.0, 27.0), (58.0, 68.0), 0.38),
            SightlineCorridor("ASC_A_RAFTERS", "A Heaven Rafters", "A Main Choke", (81.0, 18.0), (82.0, 62.0), 0.34),
            SightlineCorridor("ASC_B_LOGS", "B Market / Logs", "B Main Exit", (31.0, 32.0), (18.0, 64.0), 0.31),
            SightlineCorridor("ASC_A_TREE", "A Tree Door", "Mid Catwalk", (67.0, 36.0), (62.0, 58.0), 0.25),
        ],
        "utility_pool": [
            UtilityCandidate("ASC_U1", "Mid Market/Arch Deep Smoke", "SMOKE", "Omen / Clove", (53.5, 36.0), 8.5, 2, 150),
            UtilityCandidate("ASC_U2", "A Heaven Rafters Flush Smoke", "SMOKE", "Omen / Clove", (81.2, 26.5), 8.5, 4, 150),
            UtilityCandidate("ASC_U3", "A Main Back-Wall Recon Bolt", "RECON", "Sova / Fade", (80.0, 22.0), 14.5, 3, 0),
            UtilityCandidate("ASC_U4", "B Market Door Deny Smoke", "SMOKE", "Omen / Astra", (28.5, 39.0), 8.5, 3, 150),
            UtilityCandidate("ASC_U5", "A Rafters Deadzone Molly", "MOLLY", "KAY/O / Killjoy", (81.0, 19.0), 7.2, 5, 200),
            UtilityCandidate("ASC_U6", "Catwalk-Tree Dual Cutoff Smoke", "SMOKE", "Omen / Astra", (60.5, 51.0), 9.0, 3, 150),
            UtilityCandidate("ASC_U7", "B Logs Corner Clear Molly", "MOLLY", "Brimstone / KAY/O", (30.5, 33.0), 7.2, 5, 200),
            UtilityCandidate("ASC_U8", "Mid-Market High Recon Dart", "RECON", "Sova", (43.0, 30.0), 14.5, 3, 0),
        ],
        "execute_vectors": [
            ExecuteVector(
                "ASC_EXEC_A_SPLIT",
                "A-Main + Catwalk/Tree Split",
                "A Site",
                ("ASC_A_RAFTERS", "ASC_A_TREE", "ASC_MID_ARCH"),
                "Cancel A-Main dry swing; double-swing Tree Door behind Catwalk smoke & isolate Heaven Op.",
                "Fast 5-man A-Site crunch saving Molly for Gen/Dice post-plant.",
            ),
            ExecuteVector(
                "ASC_EXEC_B_SPLIT",
                "B-Main + Mid-to-Market Split",
                "B Site",
                ("ASC_B_LOGS", "ASC_MID_ARCH"),
                "Molly Logs anchor + pinch CT spawn via Mid Market smoke.",
                "Fast B-Lane drop & stairs control saving 200cr Molly for Lane post-plant.",
            ),
        ],
    },
    "Haven": {
        "sites": {"A Site": (84.0, 24.0), "B Site": (50.0, 32.0), "C Site": (16.0, 24.0)},
        "corridors": [
            SightlineCorridor("HAV_C_LONG", "C Site Back Plat", "C Long Cubby", (15.0, 20.0), (16.0, 76.0), 0.41),
            SightlineCorridor("HAV_A_TOWER", "A Heaven Tower", "A Long Ramp", (85.0, 18.0), (84.0, 70.0), 0.36),
            SightlineCorridor("HAV_MID_WIN", "B Site / Gonge", "Mid Window", (50.0, 35.0), (50.0, 68.0), 0.29),
            SightlineCorridor("HAV_GARAGE", "C Link Window", "Garage Doors", (33.0, 38.0), (35.0, 64.0), 0.26),
        ],
        "utility_pool": [
            UtilityCandidate("HAV_U1", "C Site Front Cross Smoke", "SMOKE", "Omen / Astra", (15.5, 38.0), 8.6, 3, 150),
            UtilityCandidate("HAV_U2", "A Tower Sightline Block Smoke", "SMOKE", "Omen / Clove", (84.5, 30.0), 8.6, 4, 150),
            UtilityCandidate("HAV_U3", "Mid Window Denial Smoke", "SMOKE", "Omen / Clove", (50.0, 56.0), 8.6, 1, 150),
            UtilityCandidate("HAV_U4", "C Back-Plat High Recon", "RECON", "Sova / Fade", (15.5, 22.0), 14.5, 3, 0),
            UtilityCandidate("HAV_U5", "A Tower Molly Flush", "MOLLY", "Breach / Killjoy", (85.0, 18.5), 7.5, 5, 200),
            UtilityCandidate("HAV_U6", "Garage Window Cutoff Smoke", "SMOKE", "Omen / Astra", (34.0, 48.0), 8.6, 3, 150),
            UtilityCandidate("HAV_U7", "A Back-Tower Recon Bolt", "RECON", "Sova", (84.5, 20.0), 14.0, 3, 0),
        ],
        "execute_vectors": [
            ExecuteVector(
                "HAV_EXEC_C_GARAGE",
                "C-Long + Garage Window Split",
                "C Site",
                ("HAV_C_LONG", "HAV_GARAGE", "HAV_MID_WIN"),
                "Hold C-Long cubby; crunch C-Link via Garage Window smoke to trade trapped Back-Plat Op.",
                "Fast C-Long plant for Long sightline saving reserve utility for retake stall.",
            ),
            ExecuteVector(
                "HAV_EXEC_A_SPLIT",
                "A-Long + A-Short Sewer Split",
                "A Site",
                ("HAV_A_TOWER", "HAV_MID_WIN"),
                "Smoke + Molly A-Tower sniper nest while Short lurk scales under Heaven.",
                "Immediate A-Site take saving Molly for Default post-plant.",
            ),
        ],
    },
    "Lotus": {
        "sites": {"A Site": (82.0, 26.0), "B Site": (50.0, 36.0), "C Site": (18.0, 26.0)},
        "corridors": [
            SightlineCorridor("LOT_A_ROOT", "A Stairs / Top", "A Root Long", (80.0, 32.0), (83.0, 76.0), 0.39),
            SightlineCorridor("LOT_C_MOUND", "C Bend / Waterfall", "C Mound Choke", (20.0, 32.0), (19.0, 72.0), 0.35),
            SightlineCorridor("LOT_B_PILLAR", "B Upper Link", "B Main Pillar", (51.0, 34.0), (50.0, 66.0), 0.27),
        ],
        "utility_pool": [
            UtilityCandidate("LOT_U1", "A Stairs Deep Sightline Smoke", "SMOKE", "Omen / Viper", (81.0, 44.0), 8.8, 2, 150),
            UtilityCandidate("LOT_U2", "C Waterfall Choke Smoke", "SMOKE", "Omen / Astra", (19.5, 43.0), 8.8, 3, 150),
            UtilityCandidate("LOT_U3", "A Tree / Stairs Haunt Recon", "RECON", "Fade", (79.5, 33.5), 14.0, 3, 0),
            UtilityCandidate("LOT_U4", "A Rubble Entry Pop-Flash", "FLASH", "Skye / Omen", (82.0, 60.0), 9.5, 4, 250),
            UtilityCandidate("LOT_U5", "C Bend Swarm / Molly", "MOLLY", "Killjoy / Viper", (20.0, 33.0), 7.5, 5, 200),
            UtilityCandidate("LOT_U6", "B Upper Link Cutoff Smoke", "SMOKE", "Omen / Astra", (50.5, 45.0), 8.6, 4, 150),
        ],
        "execute_vectors": [
            ExecuteVector(
                "LOT_EXEC_A_B_DOOR",
                "A-Root + Revolving Door B-Link Split",
                "A Site",
                ("LOT_A_ROOT", "LOT_B_PILLAR"),
                "Freeze A-Rubble; hit revolving door to B-Upper Link and collapse on A-Stairs Op.",
                "Fast A-Tree + Hut control saving Flash for CT retake.",
            ),
            ExecuteVector(
                "LOT_EXEC_C_B_SPLIT",
                "C-Mound + B-Pillar Pinch",
                "C Site",
                ("LOT_C_MOUND", "LOT_B_PILLAR"),
                "Smoke Waterfall + Molly C-Bend sniper off angle while scaling Mound.",
                "Rapid C-Site plant for Mound long post-plant.",
            ),
        ],
    },
    "Bind": {
        "sites": {"A Site": (76.0, 26.0), "B Site": (24.0, 24.0)},
        "corridors": [
            SightlineCorridor("BND_B_LONG", "B Elbow / Back", "B Long Fountain", (22.0, 22.0), (18.0, 74.0), 0.37),
            SightlineCorridor("BND_A_LAMPS", "A Heaven / Lamps", "A Short Market", (74.0, 20.0), (70.0, 64.0), 0.35),
            SightlineCorridor("BND_SHOWERS", "A Triple Box", "A Showers Exit", (82.0, 28.0), (88.0, 58.0), 0.30),
        ],
        "utility_pool": [
            UtilityCandidate("BND_U1", "A Heaven Sightline Smoke", "SMOKE", "Brimstone / Viper", (73.0, 27.0), 8.6, 3, 150),
            UtilityCandidate("BND_U2", "B Back-Site Cross Smoke", "SMOKE", "Brimstone", (20.5, 36.0), 8.6, 3, 150),
            UtilityCandidate("BND_U3", "A Lamps Clear Molly", "MOLLY", "Brimstone / Raze", (73.5, 21.0), 7.5, 5, 200),
            UtilityCandidate("BND_U4", "B Long Garden Recon", "RECON", "Fade / Skye", (21.5, 24.0), 14.0, 3, 0),
            UtilityCandidate("BND_U5", "A Showers Cross Cutoff Smoke", "SMOKE", "Viper / Brimstone", (84.0, 39.0), 8.6, 3, 150),
            UtilityCandidate("BND_U6", "A Back-Site Haunt Recon", "RECON", "Fade", (76.0, 22.0), 14.0, 3, 0),
        ],
        "execute_vectors": [
            ExecuteVector(
                "BND_EXEC_A_PINCH",
                "A-Short + Showers Pinch",
                "A Site",
                ("BND_A_LAMPS", "BND_SHOWERS"),
                "Molly Heaven/Lamps + take teleporter fake threat if Op double-holds Triple.",
                "Fast Truck + Lamps crunch saving Molly for Triple post-plant.",
            ),
            ExecuteVector(
                "BND_EXEC_B_TP",
                "B-Long Fountain + Hookah Split",
                "B Site",
                ("BND_B_LONG",),
                "Cross-smoke Back-Site & take B-Long teleporter to A-Lobby against stacked B Op.",
                "Immediate B-Elbow wrap & default plant.",
            ),
        ],
    },
    "Sunset": {
        "sites": {"A Site": (80.0, 26.0), "Mid Courtyard": (50.0, 48.0), "B Site": (20.0, 26.0)},
        "corridors": [
            SightlineCorridor("SUN_MID_TOP", "Mid Top / Tiles", "Mid Bottom", (50.0, 28.0), (50.0, 72.0), 0.39),
            SightlineCorridor("SUN_B_MAIN", "B Back Boba", "B Main Stall", (19.0, 20.0), (20.0, 68.0), 0.35),
            SightlineCorridor("SUN_A_ELBOW", "A Alley / Back", "A Main / Elbow", (81.0, 22.0), (79.0, 66.0), 0.31),
        ],
        "utility_pool": [
            UtilityCandidate("SUN_U1", "Mid Top Arch Smoke", "SMOKE", "Omen / Clove", (50.0, 38.0), 8.6, 2, 150),
            UtilityCandidate("SUN_U2", "B Boba Backline Smoke", "SMOKE", "Omen / Cypher", (19.5, 31.0), 8.6, 4, 150),
            UtilityCandidate("SUN_U3", "A Alley Sightline Smoke", "SMOKE", "Omen", (80.5, 32.0), 8.6, 4, 150),
            UtilityCandidate("SUN_U4", "B Back-Site Recon Haunt", "RECON", "Fade / Sova", (19.0, 22.0), 14.0, 3, 0),
            UtilityCandidate("SUN_U5", "Mid Tiles Flush Molly", "MOLLY", "KAY/O / Breach", (50.0, 29.0), 7.5, 5, 200),
        ],
        "execute_vectors": [
            ExecuteVector(
                "SUN_EXEC_B_MARKET",
                "B-Main + Mid-Tiles to Market Split",
                "B Site",
                ("SUN_B_MAIN", "SUN_MID_TOP"),
                "Smoke Boba + Mid Arch, flush Tiles Op with Molly and pinch Market door.",
                "Fast B-Main pillar plant saving Molly for Main post-plant.",
            ),
            ExecuteVector(
                "SUN_EXEC_A_MID",
                "A-Elbow + Mid Courtyard Split",
                "A Site",
                ("SUN_A_ELBOW", "SUN_MID_TOP"),
                "Cut Alley LoS with deep smoke and scale via Mid Top to A-Link.",
                "Fast A-Site take saving reserve utility for Alley retake.",
            ),
        ],
    },
}
