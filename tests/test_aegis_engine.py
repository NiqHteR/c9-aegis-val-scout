"""32-test verification suite for C9 AEGIS v6.6 Category 1 VALORANT Scouting, Markov-Stackelberg & Live Simulator Engine."""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from aegis_scout.counter_strat import build_full_scouting_payload, export_interactive_war_room_html
from aegis_scout.duckdb_warehouse import run_analytical_sql_rollups
from aegis_scout.grid_ingestor import (
    generate_synthetic_pro_benchmark,
    load_valid_grid_game_ids,
    parse_grid_envelope_line,
)
from aegis_scout.operator_profiler import BayesianOperatorProfiler, FoldEmpiricalBayesEncoder
from aegis_scout.utility_optimizer import (
    compute_next_round_cliff_penalty,
    segment_circle_occlusion_score,
    solve_optimal_utility_package,
    solve_stackelberg_execute_plan,
)


class TestAegisEngineV4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records, cls.meta = generate_synthetic_pro_benchmark(n_series=60, seed=2026)
        cls.profiler = BayesianOperatorProfiler(random_state=2026)
        cls.oof = cls.profiler.fit_and_validate_oof(cls.records)

    def test_01_deterministic_reproducibility(self) -> None:
        r2, _ = generate_synthetic_pro_benchmark(n_series=10, seed=2026)
        self.assertEqual(self.records[:50], r2[:50])

    def test_02_grid_session_valid_filter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            meta_dir = Path(td) / "meta"
            meta_dir.mkdir(parents=True)
            with (meta_dir / "games.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["game_id", "session_valid"])
                w.writerow(["g_valid_1", "True"])
                w.writerow(["g_bad_1", "False"])
                w.writerow(["g_valid_2", "true"])
            valid_ids, dropped = load_valid_grid_game_ids(Path(td))
            self.assertEqual(valid_ids, ["g_valid_1", "g_valid_2"])
            self.assertEqual(dropped, 1)

    def test_03_nested_grid_envelope_parser(self) -> None:
        nested = {
            "seriesId": "grid_series_99",
            "events": [
                {
                    "type": "player-bought-item",
                    "gameId": "g_ok",
                    "actor": {"teamName": "Cloud9 VCT", "money": 5400, "side": "defender", "position": {"x": 81.0, "y": 19.0}},
                    "target": {"name": "Operator"},
                    "seriesState": {"mapName": "Ascent", "roundNumber": 7},
                }
            ],
        }
        parsed = parse_grid_envelope_line(nested, {"g_ok"})
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].operator_fielded, 1)
        self.assertEqual(parsed[0].map_name, "Ascent")

    def test_04_nested_oof_calibration_and_bootstrap_ci(self) -> None:
        self.assertGreater(self.oof.oof_roc_auc, 0.98)
        self.assertLess(self.oof.oof_brier, 0.048)
        self.assertAlmostEqual(sum(self.oof.ensemble_weights.values()), 1.0, places=3)
        self.assertEqual(len(self.oof.auc_ci95), 2)
        self.assertLess(self.oof.auc_ci95[0], self.oof.auc_ci95[1])

    def test_05_leak_free_fold_encoder_shrinkage(self) -> None:
        enc = FoldEmpiricalBayesEncoder(m_smooth=12.0).fit(self.records[:200])
        unseen = self.records[0].__class__(**{**self.records[0].__dict__, "team_name": "Unseen Challenger Team"})
        t_r, ts_r, tm_r = enc.transform_one(unseen)
        self.assertAlmostEqual(t_r, enc.global_op, places=5)
        self.assertAlmostEqual(ts_r, enc.global_op, places=5)
        self.assertAlmostEqual(tm_r, enc.global_op, places=5)

    def test_06_economy_monotonicity(self) -> None:
        p0 = self.records[0]
        low_probe = p0.__class__(**{**p0.__dict__, "sniper_credits": 1900, "team_mean_credits": 2100.0, "prev_op_survived": 0, "round_phase": "ECO_FORCE", "side": "DEF"})
        high_probe = p0.__class__(**{**p0.__dict__, "sniper_credits": 5800, "team_mean_credits": 5200.0, "prev_op_survived": 0, "round_phase": "FULL_BUY", "side": "DEF"})
        self.assertGreater(self.profiler.predict_round_threat(high_probe), self.profiler.predict_round_threat(low_probe) + 0.50)

    def test_07_finite_segment_smoke_geometry(self) -> None:
        hit = segment_circle_occlusion_score((50.0, 20.0), (50.0, 70.0), (50.0, 40.0), 8.5, "SMOKE")
        behind = segment_circle_occlusion_score((50.0, 20.0), (50.0, 70.0), (50.0, 5.0), 8.5, "SMOKE")
        self.assertGreater(hit, 0.90)
        self.assertEqual(behind, 0.0)

    def test_08_continuous_2d_refinement_non_degrading(self) -> None:
        prof = self.profiler.profile_team_on_map(self.records, "Cloud9 White GC", "Ascent", side="DEF")
        pkg_disc = solve_optimal_utility_package("Ascent", prof["corridors"], 3, 650, allow_continuous_refinement=False)
        pkg_cont = solve_optimal_utility_package("Ascent", prof["corridors"], 3, 650, allow_continuous_refinement=True)
        self.assertGreaterEqual(pkg_cont["qre_robust_denial_pct"], pkg_disc["qre_robust_denial_pct"] - 1e-6)

    def test_09_stackelberg_solves_multisite_denial_bottleneck(self) -> None:
        for tname, mname in [("Cloud9 White GC", "Ascent"), ("Cloud9 VCT", "Haven")]:
            prof = self.profiler.profile_team_on_map(self.records, tname, mname, side="DEF")
            st = solve_stackelberg_execute_plan(mname, prof["corridors"], full_buy_op_prob=0.88, budget_credits=650)
            rec = st["recommended_execute"]
            self.assertGreater(rec["active_split_denial_pct"], 90.0)
            self.assertGreater(rec["recon_evoi_winprob_lift"], 0.005)

    def test_10_dirichlet_posterior_sums_to_one(self) -> None:
        prof = self.profiler.profile_team_on_map(self.records, "Cloud9 White GC", "Haven", side="DEF")
        s = sum(float(c["posterior_presence_share"]) for c in prof["corridors"])
        self.assertAlmostEqual(s, 1.0, places=3)

    def test_11_all_five_maps_stackelberg_supported(self) -> None:
        for mname in ("Ascent", "Haven", "Lotus", "Bind", "Sunset"):
            prof = self.profiler.profile_team_on_map(self.records, "Cloud9 VCT", mname, side="DEF")
            st = solve_stackelberg_execute_plan(mname, prof["corridors"], full_buy_op_prob=0.85, budget_credits=650)
            self.assertGreater(st["recommended_execute"]["total_expected_winprob_lift"], 0.052)

    def test_12_duckdb_or_sqlite_warehouse_rollup(self) -> None:
        res = run_analytical_sql_rollups(self.records)
        self.assertGreaterEqual(len(res["economy_brackets"]), 4)
        self.assertGreaterEqual(len(res["top_lethal_corridors"]), 5)

    def test_13_war_room_v4_live_whatif_simulator_export(self) -> None:
        payload = build_full_scouting_payload(self.records, self.profiler, self.meta)
        with tempfile.TemporaryDirectory() as td:
            out_h = Path(td) / "index.html"
            export_interactive_war_room_html(payload, out_h)
            txt = out_h.read_text(encoding="utf-8")
            self.assertIn("predictLiveOpProb", txt)
            self.assertIn("slCreds", txt)
            self.assertIn("RECON SPOTS OP", txt)

    def test_14_license_and_jetbrains_evidence_audit(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        sys_path_script = repo_root / "scripts" / "check_license_clean.py"
        ns: dict = {}
        exec(sys_path_script.read_text(encoding="utf-8"), ns)
        res = ns["run_audit"](repo_root)
        self.assertTrue(res["passed"], msg=f"Audit failed: {res}")

    def test_15_markov_next_round_economy_cliff_penalty(self) -> None:
        pen_safe, bank_safe = compute_next_round_cliff_penalty(spent_credits=300, attacker_reserve_after_rifles=750)
        pen_cliff, bank_cliff = compute_next_round_cliff_penalty(spent_credits=500, attacker_reserve_after_rifles=350)
        self.assertEqual(pen_safe, 0.0)
        self.assertGreaterEqual(bank_safe, 3900)
        self.assertGreater(pen_cliff, 0.005)
        self.assertLess(bank_cliff, 3900)

    def test_16_client_js_surrogate_weight_dimension(self) -> None:
        sur = self.profiler.export_client_js_surrogate()
        self.assertEqual(len(sur["weights"]), 34)
        self.assertEqual(len(sur["eco_weights"]), 34)
        self.assertIn("Ascent", sur["maps"])

    def test_17_distilled_js_surrogate_fidelity(self) -> None:
        sur = self.profiler.export_client_js_surrogate()
        self.assertLess(float(sur["distillation_oof_mae"]), 0.015)

    def test_18_sklearn18_compat_no_deprecated_penalty_kwarg(self) -> None:
        from aegis_scout import operator_profiler as op_mod
        src_code = Path(op_mod.__file__).read_text(encoding="utf-8")
        self.assertNotIn("penalty=", src_code)
        sparse_clf = self.profiler.fold_models[0]["sparse_l1_lr"].named_steps["clf"]
        hero_clf = self.profiler.fold_models[0]["mult_herodrop_lr"].named_steps["clf"]
        self.assertEqual(sparse_clf.coef_.shape[0], 29)
        self.assertGreater(hero_clf.hero_drop_mult_, 0.002)
        self.assertLess(hero_clf.hero_drop_mult_, 0.25)

    def test_19_mondrian_conformal_validity_and_regimes(self) -> None:
        mc = self.oof.mondrian_conformal
        self.assertGreaterEqual(float(mc["overall_empirical_coverage"]), 0.90)
        self.assertEqual(len(mc["regimes"]), 4)
        for r_stats in mc["regimes"].values():
            self.assertLessEqual(float(r_stats["inclusion_prob_threshold"]), 0.50)

    def test_20_quantal_response_adaptive_sniper_shift(self) -> None:
        from aegis_scout.utility_optimizer import compute_qre_corridor_distribution
        prof = self.profiler.profile_team_on_map(self.records, "Cloud9 White GC", "Ascent", side="DEF")
        corrs = prof["corridors"]
        top_cid = str(corrs[0]["corridor_id"])
        open_cid = str(corrs[1]["corridor_id"])
        denial_partial = {top_cid: 0.94, open_cid: 0.0}
        q_static, _ = compute_qre_corridor_distribution(corrs, denial_partial, qre_lambda=0.0)
        q_adapt, _ = compute_qre_corridor_distribution(corrs, denial_partial, qre_lambda=6.0)
        self.assertAlmostEqual(sum(q_adapt.values()), 1.0, places=3)
        self.assertGreater(q_adapt[open_cid], q_static[open_cid])

    def test_21_early_peek_p20_window_beat_by_utility_timeline(self) -> None:
        prof = self.profiler.profile_team_on_map(self.records, "Apex Aggro Collective", "Ascent", side="DEF")
        p20 = float(prof["p20_first_contact_sec"])
        st = solve_stackelberg_execute_plan("Ascent", prof["corridors"], full_buy_op_prob=0.90, budget_credits=650)
        for step in st["recommended_execute"]["package"]["execution_timeline"]:
            self.assertLess(float(step["exec_sec"]), p20)

    def test_22_readme_gallery_links_and_green_ci_workflow(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        readme_txt = (repo_root / "README.md").read_text(encoding="utf-8")
        self.assertIn("assets/gallery/01_WarRoom_Stackelberg_Ascent_3x2.png", readme_txt)
        self.assertIn("Mondrian", readme_txt)
        self.assertTrue((repo_root / ".github" / "workflows" / "ci.yml").is_file())
        self.assertFalse((repo_root / ".github" / "workflows" / "pages.yml").exists())

    def test_23_canonical_spdx_mit_license_for_github_about_badge(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        lic_txt = (repo_root / "LICENSE").read_text(encoding="utf-8").strip()
        self.assertTrue(lic_txt.startswith("MIT License"))
        self.assertTrue(lic_txt.endswith("SOFTWARE."))
        self.assertNotIn("Riot Games", lic_txt)
        self.assertTrue((repo_root / "NOTICE.md").is_file())
        self.assertTrue((repo_root / "AI_SHOWCASE.md").is_file())

    def test_24_all_four_conformal_regimes_exceed_90pct_target(self) -> None:
        mc = self.oof.mondrian_conformal
        for r_name in ("Eco_HeroDrop", "GlassCannon_4700_5699", "FullArmor_5700_Plus", "Saved_Carryover"):
            self.assertIn(r_name, mc["regimes"])
            self.assertGreaterEqual(float(mc["regimes"][r_name]["empirical_coverage"]), 0.895)

    def test_25_minimax_qre_improves_or_matches_static_qre_denial(self) -> None:
        prof = self.profiler.profile_team_on_map(self.records, "Apex Aggro Collective", "Haven", side="DEF")
        pkg_static = solve_optimal_utility_package("Haven", prof["corridors"], 3, 650, qre_lambda=0.0)
        pkg_minimax = solve_optimal_utility_package("Haven", prof["corridors"], 3, 650, qre_lambda=4.0)
        self.assertGreaterEqual(float(pkg_minimax["qre_robust_denial_pct"]), float(pkg_static["qre_robust_denial_pct"]) - 0.25)



    def test_26_markdown_docs_v6_metric_parity(self) -> None:
        import json as _json
        repo_root = Path(__file__).resolve().parent.parent
        rep_p = repo_root / 'dist' / 'scouting_report_v6.json'
        rep = _json.loads(rep_p.read_text(encoding='utf-8'))
        auc_str = f"{float(rep['oof_validation']['oof_roc_auc']):.5f}"
        cov_str = f"{float(rep['oof_validation']['mondrian_conformal']['overall_empirical_coverage']) * 100.0:.2f}%"
        mae_str = f"{float(rep['client_js_surrogate']['distillation_oof_mae']):.5f}"
        for rel_doc in ('README.md', 'docs/WORKFLOW_STORY.md', 'AI_SHOWCASE.md'):
            d_txt = (repo_root / rel_doc).read_text(encoding='utf-8')
            self.assertIn(auc_str, d_txt)
            self.assertIn(cov_str, d_txt)
            self.assertIn(mae_str, d_txt)
            self.assertNotIn(' ext{Op}', d_txt)
            self.assertNotIn(' lpha =', d_txt)

    def test_27_step1_v62_thumbnail_generated_and_license_clean(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        thumb = repo_root / 'assets' / 'gallery' / '00_Devpost_Step1_Thumbnail_V6_2_3x2.png'
        self.assertTrue(thumb.is_file())
        self.assertGreater(thumb.stat().st_size, 25000)



    def test_28_git_lfs_pointer_guard_and_zero_leak(self) -> None:
        import tempfile as _tf
        from aegis_scout import grid_ingestor as gi
        with _tf.TemporaryDirectory() as td:
            lfs_stub = Path(td) / 'events_1_grid.jsonl.zst'
            lfs_stub.write_text('version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 1234\n', encoding='utf-8')
            if hasattr(gi, 'is_git_lfs_pointer'):
                self.assertTrue(gi.is_git_lfs_pointer(lfs_stub))
            recs, _ = gi.ingest_grid_directory(Path(td))
            self.assertEqual(len(recs), 0)


    def test_29_deep_grid_nested_actor_state_and_round_dedup(self) -> None:
        import tempfile as _tf, json as _json
        from aegis_scout.grid_ingestor import ingest_grid_directory
        with _tf.TemporaryDirectory() as td:
            fp = Path(td) / 'events_2629390_grid.jsonl'
            ev_buy = {'events': [{'type': 'player-bought-item', 'actor': {'state': {'teamName': 'Cloud9 VCT', 'money': 5300, 'side': 'defender', 'position': {'x': 2100, 'y': -1400}}}, 'target': {'name': 'Operator'}, 'seriesState': {'games': [{'id': 'g1', 'map': {'name': 'Ascent'}, 'segments': [{'sequenceNumber': 4}]}]}}]}
            ev_kill = {'events': [{'type': 'player-killed-player', 'actor': {'state': {'teamName': 'Cloud9 VCT', 'money': 600, 'side': 'defender'}}, 'weapon': {'name': 'Operator'}, 'seriesState': {'games': [{'id': 'g1', 'map': {'name': 'Ascent'}, 'segments': [{'sequenceNumber': 4}]}]}}]}
            fp.write_text(_json.dumps(ev_buy) + '\n' + _json.dumps(ev_kill) + '\n', encoding='utf-8')
            recs, meta = ingest_grid_directory(Path(td))
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0].series_id, 'GRID_2629390')
            self.assertEqual(recs[0].operator_fielded, 1)
            self.assertEqual(recs[0].opening_kill_by_op, 1)
            self.assertEqual(meta['distinct_grid_series'], 1)


    def test_30_grid_team_actor_credit_guard_and_deep_game_inventory(self) -> None:
        import tempfile as _tf, json as _json
        from aegis_scout.grid_ingestor import ingest_grid_directory
        with _tf.TemporaryDirectory() as td:
            fp = Path(td) / 'events_9001_grid.jsonl'
            r4_buy = {'occurredAt': '2026-04-10T18:00:00Z', 'events': [{'type': 'player-bought-item', 'actor': {'type': 'player', 'id': 'p1', 'state': {'teamId': 't1', 'teamName': 'Cloud9', 'side': 'defender', 'character': {'name': 'Jett'}, 'game': {'money': 400, 'loadoutValue': 5100, 'netWorth': 5500}}}, 'target': {'type': 'item', 'id': 'operator'}, 'seriesState': {'games': [{'id': 'g9', 'map': {'name': 'Ascent'}, 'segments': [{'sequenceNumber': 4}]}]}}]}
            r4_win = {'occurredAt': '2026-04-10T18:01:00Z', 'events': [{'type': 'team-won-round', 'actor': {'type': 'team', 'id': 't2', 'state': {'name': 'Sentinels', 'game': {'money': 15800, 'netWorth': 24000}}}}]}
            r5_die = {'occurredAt': '2026-04-10T18:01:30Z', 'events': [{'type': 'player-killed-player', 'actor': {'type': 'player', 'id': 'p2', 'state': {'teamId': 't2', 'teamName': 'Sentinels', 'side': 'attacker', 'game': {'money': 1200, 'netWorth': 4800}}}, 'target': {'type': 'player', 'id': 'p1'}, 'seriesState': {'games': [{'id': 'g9', 'map': {'name': 'Ascent'}, 'segments': [{'sequenceNumber': 4}]}]}}]}
            r5_eco = {'occurredAt': '2026-04-10T18:02:10Z', 'events': [{'type': 'round-ended-freezetime', 'actor': {'type': 'player', 'id': 'p1', 'state': {'teamId': 't1', 'teamName': 'Cloud9', 'side': 'defender', 'game': {'money': 2100, 'loadoutValue': 500, 'netWorth': 2600, 'weaponKills': {'operator': 1}, 'inventory': {'items': [{'id': 'ghost'}]}}}}, 'seriesState': {'games': [{'id': 'g9', 'map': {'name': 'Ascent'}, 'segments': [{'sequenceNumber': 5}]}]}}]}
            fp.write_text('\n'.join(_json.dumps(x) for x in (r4_buy, r5_die, r4_win, r5_eco)) + '\n', encoding='utf-8')
            recs, _ = ingest_grid_directory(Path(td))
            c9_by_r = {r.round_num: r for r in recs if r.team_name == 'Cloud9'}
            self.assertEqual(c9_by_r[4].operator_fielded, 1)
            self.assertEqual(c9_by_r[4].sniper_credits, 5500)
            self.assertEqual(c9_by_r[5].operator_fielded, 0)
            self.assertLessEqual(c9_by_r[5].sniper_credits, 9000)


    def test_31_pistol_zero_op_postround_payout_guard_and_pure_c9_roster(self) -> None:
        import tempfile as _tf, json as _json
        from aegis_scout.grid_ingestor import ingest_grid_directory
        with _tf.TemporaryDirectory() as td:
            fp = Path(td) / 'events_9101_grid.jsonl'
            r12_s = {'occurredAt': '2026-04-10T19:00:00Z', 'events': [{'type': 'game-started-round', 'actor': {'type': 'player', 'id': 'p1', 'state': {'teamId': 't1', 'teamName': 'Cloud9', 'side': 'defender', 'character': {'name': 'Jett'}, 'game': {'money': 3900, 'netWorth': 3900}}}, 'seriesState': {'games': [{'id': 'g12', 'map': {'name': 'Ascent'}, 'segments': [{'sequenceNumber': 12}]}]}}]}
            r12_e = {'occurredAt': '2026-04-10T19:01:20Z', 'events': [{'type': 'game-ended-round', 'actor': {'type': 'player', 'id': 'p1', 'state': {'teamId': 't1', 'teamName': 'Cloud9', 'side': 'defender', 'game': {'money': 6900, 'netWorth': 7800, 'inventory': {'items': [{'id': 'operator'}]}}}}, 'seriesState': {'games': [{'id': 'g12', 'map': {'name': 'Ascent'}, 'segments': [{'sequenceNumber': 12}]}]}}]}
            r13_p = {'occurredAt': '2026-04-10T19:01:40Z', 'events': [{'type': 'game-started-round', 'target': {'type': 'round', 'state': {'sequenceNumber': 13, 'teams': [{'id': 't1', 'name': 'Cloud9', 'side': 'attacker', 'players': [{'id': 'p1', 'state': {'game': {'money': 800, 'inventory': {'items': [{'id': 'operator'}]}}}}]}]}}, 'seriesState': {'games': [{'id': 'g12', 'map': {'name': 'Ascent'}, 'segments': [{'sequenceNumber': 13}]}]}}]}
            r14_s = {'occurredAt': '2026-04-10T19:03:00Z', 'events': [{'type': 'game-started-round', 'actor': {'type': 'player', 'id': 'p1', 'state': {'teamId': 't1', 'teamName': 'Cloud9', 'side': 'attacker', 'game': {'money': 2100, 'netWorth': 2100}}}, 'seriesState': {'games': [{'id': 'g12', 'map': {'name': 'Ascent'}, 'segments': [{'sequenceNumber': 14}]}]}}]}
            r14_k = {'occurredAt': '2026-04-10T19:03:45Z', 'events': [{'type': 'player-killed-player', 'actor': {'type': 'player', 'id': 'p1', 'state': {'teamId': 't1', 'teamName': 'Cloud9', 'side': 'attacker', 'game': {'money': 1900}}}, 'target': {'type': 'player', 'id': 'e1'}, 'weapon': {'id': 'sheriff'}, 'seriesState': {'games': [{'id': 'g12', 'map': {'name': 'Ascent'}, 'segments': [{'sequenceNumber': 14}]}]}}]}
            r14_scav = {'occurredAt': '2026-04-10T19:04:10Z', 'events': [{'type': 'player-picked-up-item', 'actor': {'type': 'player', 'id': 'p1', 'state': {'teamId': 't1', 'teamName': 'Cloud9', 'side': 'attacker', 'game': {'money': 1900}}}, 'target': {'id': 'operator'}, 'seriesState': {'games': [{'id': 'g12', 'map': {'name': 'Ascent'}, 'segments': [{'sequenceNumber': 14}]}]}}]}
            r15_s = {'occurredAt': '2026-04-10T19:04:40Z', 'events': [{'type': 'game-started-round', 'actor': {'type': 'player', 'id': 'p1', 'state': {'teamId': 't1', 'teamName': 'Cloud9', 'side': 'attacker', 'game': {'money': 3400, 'inventory': {'items': [{'id': 'operator'}]}}}}, 'seriesState': {'games': [{'id': 'g12', 'map': {'name': 'Ascent'}, 'segments': [{'sequenceNumber': 15}]}]}}]}
            extra = [{'occurredAt': '2026-04-10T19:05:00Z', 'events': [{'type': 'game-started-round', 'actor': {'type': 'player', 'id': f'px{i}', 'state': {'teamId': f'tx{i}', 'teamName': f'VCT_Team_{i}', 'side': 'defender', 'game': {'money': 3900}}}, 'seriesState': {'games': [{'id': f'gx{i}', 'map': {'name': 'Haven'}, 'segments': [{'sequenceNumber': 2}]}]}}]} for i in range(10)]
            fp.write_text('\n'.join(_json.dumps(x) for x in (r12_s, r12_e, r13_p, r14_s, r14_k, r14_scav, r15_s, *extra)) + '\n', encoding='utf-8')
            recs, meta = ingest_grid_directory(Path(td))
            by_r = {r.round_num: r for r in recs if r.team_name == 'Cloud9'}
            self.assertEqual(by_r[12].sniper_credits, 3900)
            self.assertEqual(by_r[12].operator_fielded, 0)
            self.assertEqual(by_r[13].sniper_credits, 800)
            self.assertEqual(by_r[13].operator_fielded, 0)
            self.assertEqual(by_r[14].operator_fielded, 0)
            self.assertEqual(by_r[15].prev_op_survived, 1)
            self.assertEqual(by_r[15].operator_fielded, 1)
            self.assertGreaterEqual(int(meta.get('distinct_grid_teams', 0)), 11)

    def test_32_symmetric_prebuy_spend_four_regime_eb_and_js_surrogate_fidelity(self) -> None:
        import tempfile as _tf, json as _json
        from aegis_scout.grid_ingestor import RoundTelemetry, ingest_grid_directory
        from aegis_scout.operator_profiler import FoldEmpiricalBayesEncoder
        with _tf.TemporaryDirectory() as td:
            fp = Path(td) / 'events_9202_grid.jsonl'
            r2_b = {'occurredAt': '2026-04-11T19:02:00Z', 'events': [{'type': 'player-bought-item', 'actor': {'type': 'player', 'id': 'p_rz', 'state': {'teamId': 't9', 'teamName': 'Cloud9', 'side': 'defender', 'character': {'name': 'Raze'}, 'game': {'money': 2300}}, 'stateDelta': {'game': {'money': -2900}}}, 'target': {'id': 'vandal'}, 'seriesState': {'games': [{'id': 'g92', 'map': {'name': 'Lotus'}, 'segments': [{'sequenceNumber': 2}]}]}}]}
            r3_b = {'occurredAt': '2026-04-11T19:04:00Z', 'events': [{'type': 'player-bought-item', 'actor': {'type': 'player', 'id': 'p_rz', 'state': {'teamId': 't9', 'teamName': 'Cloud9', 'side': 'defender', 'character': {'name': 'Raze'}, 'game': {'money': 500}}, 'stateDelta': {'game': {'money': -4700}}}, 'target': {'id': 'operator'}, 'seriesState': {'games': [{'id': 'g92', 'map': {'name': 'Lotus'}, 'segments': [{'sequenceNumber': 3}]}]}}]}
            with fp.open('w', encoding='utf-8') as fh:
                _json.dump(r2_b, fh); fh.write(chr(10)); _json.dump(r3_b, fh); fh.write(chr(10))
            recs, _ = ingest_grid_directory(Path(td))
            by_r = {r.round_num: r for r in recs if r.team_name == 'Cloud9'}
            self.assertEqual(by_r[2].sniper_credits, 5200); self.assertEqual(by_r[2].operator_fielded, 0)
            self.assertEqual(by_r[3].sniper_credits, 5200); self.assertEqual(by_r[3].operator_fielded, 1)
        base = self.records[0]
        synth_tr = [RoundTelemetry(**{**base.__dict__, 'team_name': 'CarryOnlyTeam', 'map_name': 'Ascent', 'side': 'DEF', 'round_num': 4, 'sniper_credits': 3400, 'prev_op_survived': 1, 'operator_fielded': 1}) for _ in range(12)] + [RoundTelemetry(**{**base.__dict__, 'team_name': 'CarryOnlyTeam', 'map_name': 'Ascent', 'side': 'DEF', 'round_num': 6, 'sniper_credits': 5600, 'prev_op_survived': 0, 'operator_fielded': 0}) for _ in range(12)]
        enc = FoldEmpiricalBayesEncoder().fit(list(self.records[:200]) + synth_tr)
        pr_f = enc.transform_joint_prior(RoundTelemetry(**{**base.__dict__, 'team_name': 'CarryOnlyTeam', 'map_name': 'Ascent', 'side': 'DEF', 'round_num': 8, 'sniper_credits': 5600, 'prev_op_survived': 0}), is_train=False)
        pr_c = enc.transform_joint_prior(RoundTelemetry(**{**base.__dict__, 'team_name': 'CarryOnlyTeam', 'map_name': 'Ascent', 'side': 'DEF', 'round_num': 8, 'sniper_credits': 3400, 'prev_op_survived': 1}), is_train=False)
        pr_p = enc.transform_joint_prior(RoundTelemetry(**{**base.__dict__, 'team_name': 'CarryOnlyTeam', 'map_name': 'Ascent', 'side': 'DEF', 'round_num': 1, 'sniper_credits': 800, 'prev_op_survived': 0}), is_train=False)
        self.assertLess(pr_f, 0.35); self.assertGreater(pr_c, 0.70); self.assertLess(pr_p, 0.005)
        sur = self.profiler.export_client_js_surrogate()
        self.assertIn('regime_weights', sur); self.assertEqual(len(sur['regime_weights']), 4); self.assertLess(float(sur['distillation_oof_mae']), 0.030)


if __name__ == "__main__":
    unittest.main()
