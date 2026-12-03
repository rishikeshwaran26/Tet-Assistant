from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app_discovery import CatalogEntry, SOURCE_APPS_FOLDER, SOURCE_CORE_BUILTIN, SOURCE_START_MENU_USER
from window_controller import (
    WindowController,
    WindowInfo,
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


if __name__ == "__main__":
    unittest.main()
