import sys
from pathlib import Path
import unittest
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from virtual_desktop_controller import (
    VirtualDesktopCommand,
    VirtualDesktopController,
    VirtualDesktopState,
    parse_virtual_desktop_command,
    read_virtual_desktop_state,
)


def _make_ids(count: int) -> tuple[uuid.UUID, ...]:
    return tuple(uuid.UUID(int=i + 1) for i in range(count))


class VirtualDesktopControllerTests(unittest.TestCase):
    def test_parse_virtual_desktop_commands_and_rejections(self):
        self.assertEqual(
            parse_virtual_desktop_command("Show desktops."),
            VirtualDesktopCommand(action="task_view", normalized_text="show desktops"),
        )
        self.assertEqual(
            parse_virtual_desktop_command("Tet, please show Task View now!"),
            VirtualDesktopCommand(action="task_view", normalized_text="show task view"),
        )
        self.assertEqual(
            parse_virtual_desktop_command("Open Task View"),
            VirtualDesktopCommand(action="task_view", normalized_text="open task view"),
        )
        self.assertEqual(
            parse_virtual_desktop_command("Next desktop."),
            VirtualDesktopCommand(action="next", normalized_text="next desktop"),
        )
        self.assertEqual(
            parse_virtual_desktop_command("Previous desktop."),
            VirtualDesktopCommand(action="previous", normalized_text="previous desktop"),
        )
        self.assertEqual(
            parse_virtual_desktop_command("Switch to desktop 1."),
            VirtualDesktopCommand(
                action="switch_to", target_number=1, normalized_text="switch to desktop 1"
            ),
        )
        self.assertEqual(
            parse_virtual_desktop_command("Switch to desktop 4"),
            VirtualDesktopCommand(
                action="switch_to", target_number=4, normalized_text="switch to desktop 4"
            ),
        )
        self.assertEqual(
            parse_virtual_desktop_command("Switch to desktop two."),
            VirtualDesktopCommand(
                action="switch_to", target_number=2, normalized_text="switch to desktop two"
            ),
        )

        # Invalid desktop numbers are captured cleanly as desktop commands, not app switches
        invalid_zero = parse_virtual_desktop_command("Switch to desktop 0")
        self.assertIsNotNone(invalid_zero)
        assert invalid_zero is not None
        self.assertTrue(invalid_zero.invalid_number)
        self.assertIsNone(invalid_zero.target_number)

        invalid_word = parse_virtual_desktop_command("Switch to desktop foo")
        self.assertIsNotNone(invalid_word)
        assert invalid_word is not None
        self.assertTrue(invalid_word.invalid_number)

        # App switching, shell injection, and desktop creation/deletion must NOT match
        self.assertIsNone(parse_virtual_desktop_command("Switch to Chrome"))
        self.assertIsNone(parse_virtual_desktop_command("Switch to Notepad"))
        self.assertIsNone(parse_virtual_desktop_command("Create desktop"))
        self.assertIsNone(parse_virtual_desktop_command("Delete desktop 2"))
        self.assertIsNone(parse_virtual_desktop_command("Switch to desktop 1 & calc"))

    def test_numbered_switch_multi_step_boundaries_and_not_found(self):
        ids = _make_ids(4)
        state = {"idx": 1}
        sent: list[str] = []

        def fake_state() -> VirtualDesktopState:
            return VirtualDesktopState(
                desktop_ids=ids,
                current_desktop_id=ids[state["idx"] - 1],
                current_index=state["idx"],
            )

        def fake_hotkey(hk: str) -> bool:
            sent.append(hk)
            if hk == "next" and state["idx"] < 4:
                state["idx"] += 1
            elif hk == "previous" and state["idx"] > 1:
                state["idx"] -= 1
            return True

        ctrl = VirtualDesktopController(
            state_reader=fake_state,
            hotkey_sender=fake_hotkey,
            sleep_fn=lambda _s: None,
            step_delay_s=0.0,
            verify_timeout_s=0.0,
        )

        # Boundary: previous on desktop 1
        prev_res = ctrl.previous_desktop()
        self.assertEqual(prev_res.status, "boundary")
        self.assertEqual(sent, [])

        # Multi-step forward: 1 -> 4 sends 3 'next' hotkeys
        sw4 = ctrl.switch_to_desktop(4)
        self.assertEqual(sw4.status, "switched")
        self.assertEqual(sw4.current_index, 4)
        self.assertEqual(sent, ["next", "next", "next"])
        sent.clear()

        # Boundary: next on desktop 4
        next_res = ctrl.next_desktop()
        self.assertEqual(next_res.status, "boundary")
        self.assertEqual(sent, [])

        # Already active: 4 -> 4 sends nothing
        same = ctrl.switch_to_desktop(4)
        self.assertEqual(same.status, "already_active")
        self.assertEqual(sent, [])

        # Not found: desktop 5 when only 4 exist
        nf = ctrl.switch_to_desktop(5)
        self.assertEqual(nf.status, "not_found")
        self.assertIn("Only 4 virtual desktops are available", nf.message)
        self.assertEqual(sent, [])

        # Multi-step backward: 4 -> 2 sends 2 'previous' hotkeys
        sw2 = ctrl.switch_to_desktop(2)
        self.assertEqual(sw2.status, "switched")
        self.assertEqual(sw2.current_index, 2)
        self.assertEqual(sent, ["previous", "previous"])

    def test_task_view_and_error_handling(self):
        ids = _make_ids(2)
        ctrl_fail = VirtualDesktopController(
            state_reader=lambda: VirtualDesktopState(ids, ids[0], 1),
            hotkey_sender=lambda _hk: False,
            sleep_fn=lambda _s: None,
            verify_timeout_s=0.0,
        )
        tv_fail = ctrl_fail.show_task_view()
        self.assertEqual(tv_fail.status, "error")
        self.assertIn("blocked", tv_fail.message.lower())

        # Verification mismatch when Windows ignores shortcut
        ctrl_mismatch = VirtualDesktopController(
            state_reader=lambda: VirtualDesktopState(ids, ids[0], 1),
            hotkey_sender=lambda _hk: True,
            sleep_fn=lambda _s: None,
            verify_timeout_s=0.0,
        )
        mismatch = ctrl_mismatch.switch_to_desktop(2)
        self.assertEqual(mismatch.status, "error")
        self.assertIn("reports desktop 1 is active", mismatch.message)

    def test_readonly_windows_virtual_desktop_registry_read_does_not_crash(self):
        state = read_virtual_desktop_state()
        self.assertGreaterEqual(state.count, 1)
        self.assertIsNotNone(state.current_index)


if __name__ == "__main__":
    unittest.main()
