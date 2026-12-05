from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app_discovery import CatalogEntry, SOURCE_APPS_FOLDER, SOURCE_CORE_BUILTIN, SOURCE_START_MENU_USER
from window_controller import (
    SW_MAXIMIZE,
    SW_MINIMIZE,
    SW_RESTORE,
    SW_SHOWMINNOACTIVE,
    WindowController,
    WindowInfo,
    attempt_foreground_activation,
    enumerate_top_level_windows,
)


def _exe_entry(
    display_name: str,
    exe_path: Path,
    *,
    source: str = SOURCE_START_MENU_USER,
    aumid: str | None = None,
    launch_args: tuple[str, ...] = (),
) -> CatalogEntry:
    return CatalogEntry(
        app_id=f"exe:{str(exe_path).lower()}",
        display_name=display_name,
        executable_path=exe_path,
        shortcut_path=None,
        aumid=aumid,
        source=source,
        sources_seen=(source,),
        aliases=(display_name.lower(),),
        launch_method="executable",
        launch_args=launch_args,
    )


def _aumid_entry(display_name: str, aumid: str) -> CatalogEntry:
    return CatalogEntry(
        app_id=f"aumid:{aumid.lower()}",
        display_name=display_name,
        executable_path=None,
        shortcut_path=None,
        aumid=aumid,
        source=SOURCE_APPS_FOLDER,
        sources_seen=(SOURCE_APPS_FOLDER,),
        aliases=(display_name.lower(),),
        launch_method="aumid",
        launch_args=(),
    )


class WindowControllerTests(unittest.TestCase):
    def test_close_single_win32_window_and_preserve_unsaved_prompt_behavior(self):
        notepad_entry = _exe_entry("Notepad", Path(r"C:\Windows\System32\notepad.exe"), source=SOURCE_CORE_BUILTIN)
        chrome_win = WindowInfo(201, 2001, "Example - Google Chrome", "Chrome_WidgetWin_1", r"C:\Program Files\Google\Chrome\Application\chrome.exe", "chrome.exe")
        notepad_win = WindowInfo(101, 1001, "*Untitled - Notepad", "Notepad", r"C:\Windows\System32\notepad.exe", "notepad.exe")

        closed_hwnds: list[int] = []
        active_windows = [chrome_win, notepad_win]

        def fake_wm_close(hwnd: int) -> bool:
            closed_hwnds.append(hwnd)
            # Simulate unsaved-work dialog keeping window open after graceful WM_CLOSE
            return True

        controller = WindowController(
            window_enumerator=lambda: active_windows,
            post_close_fn=fake_wm_close,
            current_pid_fn=lambda: 9999,
        )
        res = controller.close_for_entries((notepad_entry,), query_label="notepad")
        self.assertEqual(res.status, "closed")
        self.assertEqual(closed_hwnds, [101])
        self.assertEqual(res.closed_window, notepad_win)
        self.assertIn("Notepad", res.message)
        # Unrelated Chrome window untouched
        self.assertNotIn(201, closed_hwnds)

    def test_close_packaged_store_apps_and_hosted_applicationframe_precisely(self):
        wa_entry = _aumid_entry("WhatsApp", "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App")
        calc_entry = _exe_entry("Calculator", Path(r"C:\Windows\System32\calc.exe"), source=SOURCE_CORE_BUILTIN)
        firefox_entry = _aumid_entry("Firefox", "Mozilla.Firefox_n80bbvh6b1yt2!App")

        # Packaged Windows 11 apps: direct WinUI WhatsApp + UWP Calculator & Settings inside ApplicationFrameHost
        wa_win = WindowInfo(
            301,
            3001,
            "WhatsApp",
            "WinUIDesktopWin32WindowClass",
            r"C:\Program Files\WindowsApps\5319275A.WhatsAppDesktop_2.25.0_x64__cv1g1gvanyjgm\WhatsApp.exe",
            "whatsapp.exe",
            aumid="5319275a.whatsappdesktop_cv1g1gvanyjgm!app",
            package_family_name="5319275a.whatsappdesktop_cv1g1gvanyjgm",
        )
        calc_frame = WindowInfo(
            302,
            4000,
            "Calculator",
            "ApplicationFrameWindow",
            r"C:\Windows\System32\ApplicationFrameHost.exe",
            "applicationframehost.exe",
            child_exe_names=("calculatorapp.exe",),
            child_aumids=("microsoft.windowscalculator_8wekyb3d8bbwe!app",),
            child_package_families=("microsoft.windowscalculator_8wekyb3d8bbwe",),
        )
        settings_frame = WindowInfo(
            303,
            4000,
            "Settings",
            "ApplicationFrameWindow",
            r"C:\Windows\System32\ApplicationFrameHost.exe",
            "applicationframehost.exe",
            child_exe_names=("systemsettings.exe",),
            child_aumids=("windows.immersivecontrolpanel_cw5n1h2txyewy!microsoft.windows.immersivecontrolpanel",),
            child_package_families=("windows.immersivecontrolpanel_cw5n1h2txyewy",),
        )
        firefox_win = WindowInfo(
            304,
            3004,
            "Mozilla Firefox",
            "MozillaWindowClass",
            r"C:\Program Files\WindowsApps\Mozilla.Firefox_161.0_x64__n80bbvh6b1yt2\VFS\ProgramFiles\Firefox Package Root\firefox.exe",
            "firefox.exe",
            aumid="mozilla.firefox_n80bbvh6b1yt2!app",
            package_family_name="mozilla.firefox_n80bbvh6b1yt2",
        )

        closed: list[int] = []
        controller = WindowController(
            window_enumerator=lambda: [wa_win, calc_frame, settings_frame, firefox_win],
            post_close_fn=lambda hwnd: (closed.append(hwnd) or True),
            current_pid_fn=lambda: 9999,
        )

        # Closing Calculator closes ONLY hwnd 302, never Settings hwnd 303 on same ApplicationFrameHost pid!
        c_res = controller.close_for_entries((calc_entry,), query_label="calculator")
        self.assertEqual(c_res.status, "closed")
        self.assertEqual(closed, [302])

        closed.clear()
        w_res = controller.close_for_entries((wa_entry,), query_label="whatsapp")
        self.assertEqual(w_res.status, "closed")
        self.assertEqual(closed, [301])

        closed.clear()
        f_res = controller.close_for_entries((firefox_entry,), query_label="firefox")
        self.assertEqual(f_res.status, "closed")
        self.assertEqual(closed, [304])

    def test_no_matching_window_and_multiple_windows_ask_user(self):
        vlc_entry = _exe_entry("VLC media player", Path(r"C:\Program Files\VideoLAN\VLC\vlc.exe"))
        vscode_user = _exe_entry("Visual Studio Code", Path(r"C:\Users\user\Code.exe"))
        vscode_sys = _exe_entry("Visual Studio Code", Path(r"C:\Program Files\Microsoft VS Code\Code.exe"))

        empty_ctrl = WindowController(
            window_enumerator=lambda: [],
            post_close_fn=lambda _hwnd: self.fail("Should not post WM_CLOSE when no window is open"),
            current_pid_fn=lambda: 9999,
        )
        not_open = empty_ctrl.close_for_entries((vlc_entry,), query_label="vlc")
        self.assertEqual(not_open.status, "not_open")
        self.assertIn("not currently open", not_open.message.lower())

        vs1 = WindowInfo(401, 4100, "projA - Visual Studio Code", "Chrome_WidgetWin_1", r"C:\Users\user\Code.exe", "code.exe")
        vs2 = WindowInfo(402, 4100, "projB - Visual Studio Code", "Chrome_WidgetWin_1", r"C:\Users\user\Code.exe", "code.exe")

        closed: list[int] = []
        one_open_ctrl = WindowController(
            window_enumerator=lambda: [vs1],
            post_close_fn=lambda hwnd: (closed.append(hwnd) or True),
            current_pid_fn=lambda: 9999,
        )
        # Dual VS Code installs with 1 open window deduplicate by hwnd and close cleanly
        single_vs = one_open_ctrl.close_for_entries((vscode_user, vscode_sys), query_label="vs code")
        self.assertEqual(single_vs.status, "closed")
        self.assertEqual(closed, [401])

        closed.clear()
        multi_open_ctrl = WindowController(
            window_enumerator=lambda: [vs1, vs2],
            post_close_fn=lambda hwnd: (closed.append(hwnd) or True),
            current_pid_fn=lambda: 9999,
        )
        ambig = multi_open_ctrl.close_for_entries((vscode_user, vscode_sys), query_label="vs code")
        self.assertEqual(ambig.status, "ambiguous")
        self.assertEqual(closed, [])
        self.assertEqual(len(ambig.matched_windows), 2)
        self.assertIn("specify", ambig.message.lower())

    def test_tet_self_and_system_process_protection(self):
        tet_win = WindowInfo(501, 5555, "Tet", "Qt672QWindow", r"C:\Projects\Ai Agent\my_assistant\.venv\Scripts\python.exe", "python.exe")
        explorer_win = WindowInfo(502, 5002, "Documents", "CabinetWClass", r"C:\Windows\explorer.exe", "explorer.exe")
        taskmgr_win = WindowInfo(503, 5003, "Task Manager", "TaskManagerWindow", r"C:\Windows\System32\Taskmgr.exe", "taskmgr.exe")
        settings_win = WindowInfo(
            504,
            5004,
            "Settings",
            "ApplicationFrameWindow",
            r"C:\Windows\System32\ApplicationFrameHost.exe",
            "applicationframehost.exe",
            child_exe_names=("systemsettings.exe",),
            child_aumids=("windows.immersivecontrolpanel_cw5n1h2txyewy!microsoft.windows.immersivecontrolpanel",),
            child_package_families=("windows.immersivecontrolpanel_cw5n1h2txyewy",),
        )
        fake_bad_entry = _exe_entry("Python", Path(r"C:\Projects\Ai Agent\my_assistant\.venv\Scripts\python.exe"))
        fake_explorer = _exe_entry("File Explorer", Path(r"C:\Windows\explorer.exe"))
        fake_taskmgr = _exe_entry("Task Manager", Path(r"C:\Windows\System32\Taskmgr.exe"))
        fake_settings = _aumid_entry("Settings", "windows.immersivecontrolpanel_cw5n1h2txyewy!microsoft.windows.immersivecontrolpanel")

        controller = WindowController(
            window_enumerator=lambda: [tet_win, explorer_win, taskmgr_win, settings_win],
            post_close_fn=lambda _hwnd: self.fail("Protected windows must never receive WM_CLOSE"),
            current_pid_fn=lambda: 5555,
        )

        for entry, label in (
            (fake_bad_entry, "python"),
            (fake_explorer, "file explorer"),
            (fake_taskmgr, "task manager"),
            (fake_settings, "settings"),
        ):
            res = controller.close_for_entries((entry,), query_label=label)
            self.assertEqual(res.status, "protected", label)

        # Even if an entry somehow spoofed its display name to target Tet's PID, pid == current_pid blocks it!
        spoofed_entry = _exe_entry("Benign App", Path(r"C:\Apps\benign.exe"))
        same_pid_tet = WindowInfo(505, 5555, "Tet Overlay", "Qt672QWindow", r"C:\Apps\benign.exe", "benign.exe")
        pid_guard_ctrl = WindowController(
            window_enumerator=lambda: [same_pid_tet],
            post_close_fn=lambda _hwnd: self.fail("Tet PID must never be closed"),
            current_pid_fn=lambda: 5555,
        )
        res_pid = pid_guard_ctrl.close_for_entries((spoofed_entry,), query_label="benign app")
        self.assertEqual(res_pid.status, "protected")

    def test_post_message_and_enumerator_errors_handled_gracefully(self):
        vlc_entry = _exe_entry("VLC media player", Path(r"C:\Program Files\VideoLAN\VLC\vlc.exe"))
        vlc_win = WindowInfo(601, 6001, "VLC media player", "QtQWindowIcon", r"C:\Program Files\VideoLAN\VLC\vlc.exe", "vlc.exe")

        fail_post = WindowController(
            window_enumerator=lambda: [vlc_win],
            post_close_fn=lambda _hwnd: False,
            current_pid_fn=lambda: 9999,
        )
        res_fail = fail_post.close_for_entries((vlc_entry,), query_label="vlc")
        self.assertEqual(res_fail.status, "error")

        exc_enum = WindowController(
            window_enumerator=lambda: (_ for _ in ()).throw(OSError("EnumWindows failed")),
            post_close_fn=lambda _hwnd: False,
            current_pid_fn=lambda: 9999,
        )
        res_enum = exc_enum.close_for_entries((vlc_entry,), query_label="vlc")
        self.assertEqual(res_enum.status, "error")
        self.assertIn("EnumWindows failed", res_enum.error or "")

    def test_readonly_win32_enumeration_does_not_crash(self):
        windows = enumerate_top_level_windows()
        self.assertIsInstance(windows, list)

    def test_minimize_maximize_restore_state_transitions_and_idempotency(self):
        chrome_entry = _exe_entry("Google Chrome", Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"), source=SOURCE_CORE_BUILTIN)
        sw_calls: list[tuple[int, int]] = []

        # 1. Foreground Chrome -> SW_MINIMIZE; Background Chrome -> SW_SHOWMINNOACTIVE
        chrome_normal = WindowInfo(701, 7001, "Tab - Google Chrome", "Chrome_WidgetWin_1", r"C:\Program Files\Google\Chrome\Application\chrome.exe", "chrome.exe")
        fg_ctrl = WindowController(
            window_enumerator=lambda: [chrome_normal],
            show_window_fn=lambda hwnd, cmd: (sw_calls.append((hwnd, cmd)) or True),
            foreground_window_fn=lambda: 701,
            current_pid_fn=lambda: 9999,
        )
        res_min_fg = fg_ctrl.perform_action_for_entries((chrome_entry,), action="minimize", query_label="chrome")
        self.assertEqual(res_min_fg.status, "minimized")
        self.assertEqual(sw_calls, [(701, SW_MINIMIZE)])

        sw_calls.clear()
        bg_ctrl = WindowController(
            window_enumerator=lambda: [chrome_normal],
            show_window_fn=lambda hwnd, cmd: (sw_calls.append((hwnd, cmd)) or True),
            foreground_window_fn=lambda: 9998,
            current_pid_fn=lambda: 9999,
        )
        res_min_bg = bg_ctrl.perform_action_for_entries((chrome_entry,), action="minimize", query_label="chrome")
        self.assertEqual(res_min_bg.status, "minimized")
        self.assertEqual(sw_calls, [(701, SW_SHOWMINNOACTIVE)])

        # 2. Already minimized -> idempotent no-op, ShowWindowAsync not called
        sw_calls.clear()
        chrome_min = WindowInfo(701, 7001, "Tab - Google Chrome", "Chrome_WidgetWin_1", r"C:\Program Files\Google\Chrome\Application\chrome.exe", "chrome.exe", is_minimized=True)
        already_min_ctrl = WindowController(
            window_enumerator=lambda: [chrome_min],
            show_window_fn=lambda hwnd, cmd: (sw_calls.append((hwnd, cmd)) or True),
            current_pid_fn=lambda: 9999,
        )
        res_min_noop = already_min_ctrl.perform_action_for_entries((chrome_entry,), action="minimize", query_label="chrome")
        self.assertEqual(res_min_noop.status, "already_in_state")
        self.assertEqual(sw_calls, [])

        # Maximize from minimized works (SW_MAXIMIZE)
        res_max_from_min = already_min_ctrl.perform_action_for_entries((chrome_entry,), action="maximize", query_label="chrome")
        self.assertEqual(res_max_from_min.status, "maximized")
        self.assertEqual(sw_calls, [(701, SW_MAXIMIZE)])

        # 3. Already maximized -> idempotent no-op; Restore un-maximizes cleanly (SW_RESTORE)
        sw_calls.clear()
        chrome_max = WindowInfo(701, 7001, "Tab - Google Chrome", "Chrome_WidgetWin_1", r"C:\Program Files\Google\Chrome\Application\chrome.exe", "chrome.exe", is_maximized=True)
        max_ctrl = WindowController(
            window_enumerator=lambda: [chrome_max],
            show_window_fn=lambda hwnd, cmd: (sw_calls.append((hwnd, cmd)) or True),
            current_pid_fn=lambda: 9999,
        )
        res_max_noop = max_ctrl.perform_action_for_entries((chrome_entry,), action="maximize", query_label="chrome")
        self.assertEqual(res_max_noop.status, "already_in_state")
        self.assertEqual(sw_calls, [])

        res_restore_max = max_ctrl.perform_action_for_entries((chrome_entry,), action="restore", query_label="chrome")
        self.assertEqual(res_restore_max.status, "restored")
        self.assertEqual(sw_calls, [(701, SW_RESTORE)])

        # 4. Already normal (neither minimized nor maximized) -> Restore is no-op
        sw_calls.clear()
        res_restore_noop = bg_ctrl.perform_action_for_entries((chrome_entry,), action="restore", query_label="chrome")
        self.assertEqual(res_restore_noop.status, "already_in_state")
        self.assertEqual(sw_calls, [])

    def test_switch_restores_minimized_preserves_maximized_and_verifies_foreground(self):
        notepad_entry = _exe_entry("Notepad", Path(r"C:\Windows\System32\notepad.exe"), source=SOURCE_CORE_BUILTIN)
        events: list[str] = []

        # 1. Minimized Notepad -> SW_RESTORE BEFORE SetForeground activation
        np_min = WindowInfo(801, 8001, "notes.txt - Notepad", "Notepad", r"C:\Windows\System32\notepad.exe", "notepad.exe", is_minimized=True)
        min_ctrl = WindowController(
            window_enumerator=lambda: [np_min],
            show_window_fn=lambda hwnd, cmd: (events.append(f"show:{hwnd}:{cmd}") or True),
            focus_window_fn=lambda hwnd: (events.append(f"focus:{hwnd}") or (True, None)),
            foreground_window_fn=lambda: 100,
            current_pid_fn=lambda: 9999,
        )
        res_min_switch = min_ctrl.perform_action_for_entries((notepad_entry,), action="switch", query_label="notepad")
        self.assertEqual(res_min_switch.status, "switched")
        self.assertEqual(events, [f"show:801:{SW_RESTORE}", "focus:801"])

        # 2. Already maximized background Notepad -> MUST NOT call SW_RESTORE (preserves maximized state)
        events.clear()
        np_max = WindowInfo(802, 8002, "notes.txt - Notepad", "Notepad", r"C:\Windows\System32\notepad.exe", "notepad.exe", is_maximized=True)
        max_ctrl = WindowController(
            window_enumerator=lambda: [np_max],
            show_window_fn=lambda hwnd, cmd: (events.append(f"show:{hwnd}:{cmd}") or True),
            focus_window_fn=lambda hwnd: (events.append(f"focus:{hwnd}") or (True, None)),
            foreground_window_fn=lambda: 100,
            current_pid_fn=lambda: 9999,
        )
        res_max_switch = max_ctrl.perform_action_for_entries((notepad_entry,), action="switch", query_label="notepad")
        self.assertEqual(res_max_switch.status, "switched")
        self.assertEqual(events, ["focus:802"])

        # 3. Already foreground active window -> already_active without unnecessary API calls
        events.clear()
        active_ctrl = WindowController(
            window_enumerator=lambda: [np_max],
            show_window_fn=lambda hwnd, cmd: (events.append(f"show:{hwnd}:{cmd}") or True),
            focus_window_fn=lambda hwnd: (events.append(f"focus:{hwnd}") or (True, None)),
            foreground_window_fn=lambda: 802,
            current_pid_fn=lambda: 9999,
        )
        res_active = active_ctrl.perform_action_for_entries((notepad_entry,), action="switch", query_label="notepad")
        self.assertEqual(res_active.status, "already_active")
        self.assertEqual(events, [])

        # 4. Windows foreground lock / UIPI failure reported cleanly
        fail_ctrl = WindowController(
            window_enumerator=lambda: [np_max],
            show_window_fn=lambda *_a: True,
            focus_window_fn=lambda _hwnd: (False, "Windows prevented foreground focus transfer"),
            foreground_window_fn=lambda: 100,
            current_pid_fn=lambda: 9999,
        )
        res_locked = fail_ctrl.perform_action_for_entries((notepad_entry,), action="switch", query_label="notepad")
        self.assertEqual(res_locked.status, "error")
        self.assertIn("prevented foreground focus", res_locked.error or "")

    def test_attempt_foreground_activation_attach_detach_and_uipi_failure(self):
        # 1. Direct SetForegroundWindow fails -> AttachThreadInput attaches, retries, and detaches reliably
        state = {"fg": 100, "attached": []}

        def fake_set_fg_retry(hwnd: int) -> bool:
            if len(state["attached"]) == 1 and state["attached"][0][2] is True:
                state["fg"] = hwnd
                return True
            return False

        ok, err = attempt_foreground_activation(
            200,
            is_window_fn=lambda _h: True,
            get_foreground_fn=lambda: state["fg"],
            set_foreground_fn=fake_set_fg_retry,
            bring_to_top_fn=lambda _h: True,
            get_thread_id_fn=lambda h: 1111 if h == 100 else 2222,
            current_thread_id_fn=lambda: 3333,
            attach_thread_input_fn=lambda c, t, f: (state["attached"].append((c, t, f)) or True),
        )
        self.assertTrue(ok)
        self.assertIsNone(err)
        self.assertEqual(state["attached"], [(3333, 1111, True), (3333, 1111, False)])

        # 2. UIPI blocks transfer -> reports failure honestly after clean detach
        detach_log: list[bool] = []
        ok_blocked, err_blocked = attempt_foreground_activation(
            200,
            is_window_fn=lambda _h: True,
            get_foreground_fn=lambda: 100,
            set_foreground_fn=lambda _h: False,
            bring_to_top_fn=lambda _h: False,
            get_thread_id_fn=lambda _h: 1111,
            current_thread_id_fn=lambda: 3333,
            attach_thread_input_fn=lambda _c, _t, f: (detach_log.append(f) or True),
        )
        self.assertFalse(ok_blocked)
        self.assertIn("foreground focus transfer", err_blocked or "")
        self.assertEqual(detach_log, [True, False])

    def test_uwp_window_management_and_protections(self):
        calc_entry = _exe_entry("Calculator", Path(r"C:\Windows\System32\calc.exe"), source=SOURCE_CORE_BUILTIN)
        settings_entry = _aumid_entry("Settings", "windows.immersivecontrolpanel_cw5n1h2txyewy!microsoft.windows.immersivecontrolpanel")
        tet_entry = _exe_entry("Tet", Path(r"C:\Python314\python.exe"))

        calc_frame = WindowInfo(
            901, 4000, "Calculator", "ApplicationFrameWindow",
            r"C:\Windows\System32\ApplicationFrameHost.exe", "applicationframehost.exe",
            child_exe_names=("calculatorapp.exe",),
            child_aumids=("microsoft.windowscalculator_8wekyb3d8bbwe!app",),
            child_package_families=("microsoft.windowscalculator_8wekyb3d8bbwe",),
            is_minimized=True,
        )
        settings_frame = WindowInfo(
            902, 4000, "Settings", "ApplicationFrameWindow",
            r"C:\Windows\System32\ApplicationFrameHost.exe", "applicationframehost.exe",
            child_exe_names=("systemsettings.exe",),
            child_aumids=("windows.immersivecontrolpanel_cw5n1h2txyewy!microsoft.windows.immersivecontrolpanel",),
            child_package_families=("windows.immersivecontrolpanel_cw5n1h2txyewy",),
        )
        tet_win = WindowInfo(903, 5555, "Tet", "Qt672QWindow", r"C:\Python314\python.exe", "python.exe")

        events: list[tuple[str, int, int]] = []
        ctrl = WindowController(
            window_enumerator=lambda: [calc_frame, settings_frame, tet_win],
            show_window_fn=lambda hwnd, cmd: (events.append(("show", hwnd, cmd)) or True),
            focus_window_fn=lambda hwnd: (events.append(("focus", hwnd, 0)) or (True, None)),
            foreground_window_fn=lambda: 100,
            current_pid_fn=lambda: 5555,
        )

        # Switch to minimized UWP Calculator restores & focuses ONLY Calculator frame 901 (not Settings 902)
        res = ctrl.perform_action_for_entries((calc_entry,), action="switch", query_label="calculator")
        self.assertEqual(res.status, "switched")
        self.assertEqual(events, [("show", 901, SW_RESTORE), ("focus", 901, 0)])

        # Protected windows blocked across minimize/maximize/restore/switch
        for act in ("minimize", "maximize", "restore", "switch"):
            self.assertEqual(ctrl.perform_action_for_entries((settings_entry,), action=act, query_label="settings").status, "protected")
            self.assertEqual(ctrl.perform_action_for_entries((tet_entry,), action=act, query_label="tet").status, "protected")

        # ShowWindowAsync failure or OSError handled safely
        err_ctrl = WindowController(
            window_enumerator=lambda: [calc_frame],
            show_window_fn=lambda *_a: (_ for _ in ()).throw(OSError("Access is denied")),
            current_pid_fn=lambda: 5555,
        )
        err_res = err_ctrl.perform_action_for_entries((calc_entry,), action="maximize", query_label="calculator")
        self.assertEqual(err_res.status, "error")
        self.assertIn("Access is denied", err_res.error or "")

    def test_global_window_switch_key_sequences_and_modifier_release_on_error(self):
        from window_controller import (
            VK_LSHIFT,
            VK_MENU,
            VK_TAB,
            build_window_switch_key_events,
            send_global_window_switch_hotkey,
        )

        self.assertEqual(
            build_window_switch_key_events("next"),
            ((VK_MENU, False), (VK_TAB, False), (VK_TAB, True), (VK_MENU, True)),
        )
        self.assertEqual(
            build_window_switch_key_events("previous"),
            (
                (VK_MENU, False),
                (VK_LSHIFT, False),
                (VK_TAB, False),
                (VK_TAB, True),
                (VK_LSHIFT, True),
                (VK_MENU, True),
            ),
        )

        # Normal send succeeds in one call with all key-ups included
        sent_batches = []
        self.assertTrue(
            send_global_window_switch_hotkey(
                "previous", send_events_fn=lambda evs: sent_batches.append(tuple(evs)) or True
            )
        )
        self.assertEqual(len(sent_batches), 1)
        self.assertEqual(sent_batches[0][-3:], ((VK_TAB, True), (VK_LSHIFT, True), (VK_MENU, True)))

        # Failure mid-send still triggers explicit modifier key-up cleanup
        cleanup_batches = []

        def _fail_first(evs):
            cleanup_batches.append(tuple(evs))
            if len(cleanup_batches) == 1:
                return False
            return True

        self.assertFalse(send_global_window_switch_hotkey("previous", send_events_fn=_fail_first))
        self.assertEqual(len(cleanup_batches), 2)
        self.assertEqual(
            cleanup_batches[1],
            ((VK_TAB, True), (VK_LSHIFT, True), (VK_MENU, True)),
        )


if __name__ == "__main__":
    unittest.main()
