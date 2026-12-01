"""展場版契約測試：設定與預設值一致、設定驗證、訪客指標規格表、量表正規化。"""

import math
import unittest
from dataclasses import fields

from aipunk_studio.config import load_config
from aipunk_studio.core.dance_metrics import METRIC_KEYS
from aipunk_studio.exhibit import contracts as c


class ExhibitConfigTest(unittest.TestCase):
    def test_defaults_match_default_toml(self):
        """dataclass 的預設值與 config/default.toml 的 [exhibit] 必須一致，兩邊不能各改各的。"""
        from_toml = c.ExhibitConfig.from_cfg(load_config())
        self.assertEqual(from_toml, c.ExhibitConfig())

    def test_toml_covers_every_field(self):
        raw = load_config()["exhibit"]
        self.assertEqual(set(raw), {f.name for f in fields(c.ExhibitConfig)})

    def test_missing_section_uses_defaults(self):
        self.assertEqual(c.ExhibitConfig.from_cfg({}), c.ExhibitConfig())

    def test_lists_become_tuples(self):
        cfg = c.ExhibitConfig.from_cfg({"exhibit": {"card_metrics": ["power"], "retry_s": [3]}})
        self.assertEqual(cfg.card_metrics, ("power",))
        self.assertEqual(cfg.retry_s, (3,))

    def test_unknown_key_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "未知的設定鍵"):
            c.ExhibitConfig.from_cfg({"exhibit": {"max_visitor": 3}})  # 少了 s：拼字錯誤不能默默吞掉

    def test_validation(self):
        bad = [
            {"min_distance_m": 3.0, "max_distance_m": 2.0},
            {"min_distance_m": 0.0},
            {"max_visitors": 0},
            {"max_visitors": 5},      # 訪客色只有 4 個名額
            {"view3d": "opengl"},
            {"arrive_s": 0},
            {"leave_s": -1},
            {"idle_after_s": 0},
            {"stall_s": 0},
            {"privacy": "blur"},
            {"card_metrics": ()},
            {"card_metrics": ("vitality", "vitality")},
            {"card_metrics": ("nope",)},
            {"retry_s": ()},
            {"retry_s": (1.0, 0.0)},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                c.ExhibitConfig(**kwargs)


class ExhibitDesignTest(unittest.TestCase):
    def test_visitor_slots_match_theme_colors(self):
        from aipunk_studio.exhibit import theme
        self.assertEqual(c.MAX_VISITORS, len(theme.VISITOR_COLORS))
        self.assertEqual(c.MAX_VISITORS, len(theme.STRIPE_ANGLES))

    def test_new_defaults(self):
        cfg = c.ExhibitConfig()
        self.assertTrue(cfg.mirror)
        self.assertEqual(cfg.view3d, "painter")
        self.assertEqual(c.VIEW3D_MODES, ("painter", "gl", "off"))

    def test_card_slot_defaults_to_zero(self):
        card = c.VisitorCard(1, "#fff", 2.0, False, None, ())
        self.assertEqual(card.slot, 0)

    def test_new_widget_protocols(self):
        class Stage:
            def set_scene(self, state): pass
            def show_frame(self, out, cards): pass
            def anchors(self): return {}

        class View3D:
            def show_people(self, people, cards): pass

        self.assertIsInstance(Stage(), c.StageWidget)
        self.assertIsInstance(View3D(), c.Stage3DWidget)
        self.assertNotIsInstance(View3D(), c.StageWidget)


class VisitorMetricSpecTest(unittest.TestCase):
    def test_keys_unique(self):
        self.assertEqual(len(set(c.VISITOR_METRIC_KEYS)), len(c.VISITOR_METRICS))

    def test_sources_are_real_metrics(self):
        for spec in c.VISITOR_METRICS:
            self.assertIn(spec.source, METRIC_KEYS, spec.key)

    def test_ranges_are_valid(self):
        for spec in c.VISITOR_METRICS:
            with self.subTest(spec.key):
                self.assertLess(spec.lo, spec.hi)
                self.assertIn(spec.scale, ("linear", "log"))
                if spec.scale == "log":
                    self.assertGreater(spec.lo, 0)  # log10 的定義域

    def test_default_cards_use_known_metrics(self):
        for key in c.ExhibitConfig().card_metrics:
            self.assertIn(key, c.VISITOR_METRIC_BY_KEY)


class NormalizeMetricTest(unittest.TestCase):
    linear = c.VisitorMetricSpec("t", "測", "energy", 0.0, 10.0)
    log = c.VisitorMetricSpec("t", "測", "energy", 1.0, 100.0, scale="log")
    inverted = c.VisitorMetricSpec("t", "測", "sway", 0.0, 0.25, invert=True)

    def test_linear_and_clamp(self):
        self.assertEqual(c.normalize_metric(self.linear, 5.0), 0.5)
        self.assertEqual(c.normalize_metric(self.linear, -3.0), 0.0)
        self.assertEqual(c.normalize_metric(self.linear, 99.0), 1.0)

    def test_log(self):
        self.assertAlmostEqual(c.normalize_metric(self.log, 10.0), 0.5)
        self.assertEqual(c.normalize_metric(self.log, 0.0), 0.0)   # 0 不能讓 log 爆掉
        self.assertEqual(c.normalize_metric(self.log, 1e6), 1.0)

    def test_invert(self):
        self.assertEqual(c.normalize_metric(self.inverted, 0.0), 1.0)
        self.assertEqual(c.normalize_metric(self.inverted, 0.25), 0.0)

    def test_missing_values(self):
        for raw in (None, math.nan, math.inf):
            self.assertIsNone(c.normalize_metric(self.linear, raw))

    def test_all_specs_stay_in_unit_interval(self):
        for spec in c.VISITOR_METRICS:
            for raw in (-5.0, 0.0, spec.lo, spec.hi, 1e12):
                v = c.normalize_metric(spec, raw)
                self.assertTrue(0.0 <= v <= 1.0, (spec.key, raw, v))


class ProtocolShapeTest(unittest.TestCase):
    def test_runtime_checkable_protocols_accept_conforming_objects(self):
        class Tracker:
            state = c.SceneState.IDLE
            visitors = frozenset()
            def update(self, people, t): return []
            def reset(self): pass

        class Builder:
            def update(self, people, t): return []
            def reset(self): pass

        class Page:
            def set_scene(self, state): pass
            def show_frame(self, out, cards): pass

        self.assertIsInstance(Tracker(), c.SceneTracker)
        self.assertIsInstance(Builder(), c.CardBuilder)
        self.assertIsInstance(Page(), c.LiveScreenWidget)
        self.assertNotIsInstance(object(), c.SceneTracker)

    def test_event_is_immutable(self):
        event = c.SceneEvent(c.EventKind.SCENE_ENTER, 1.0)
        self.assertIsNone(event.track_id)
        with self.assertRaises(Exception):
            event.t = 2.0


if __name__ == "__main__":
    unittest.main()
