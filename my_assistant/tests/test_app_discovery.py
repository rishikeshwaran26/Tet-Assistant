from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app_discovery import (
    AppDiscoveryEngine,
    RawAppsFolderItem,
    RawRegistryAppPath,
    RawShortcutInfo,
    SOURCE_APPS_FOLDER,
    SOURCE_APP_PATHS_HKCU,
    SOURCE_APP_PATHS_HKLM,
    SOURCE_CORE_BUILTIN,
    SOURCE_START_MENU_COMMON,
    SOURCE_START_MENU_USER,
    SOURCE_SYSTEM_CURATED,
    activate_aumid,
    is_valid_aumid,
    scan_registry_app_paths,
    scan_start_menu,
    validate_exe_path,
    validate_shortcut_arguments,
)


class _FakeRegKey:
    def __init__(self, tree: dict[str, object], view_flag: int = 0):
        self._tree = tree
        self.view_flag = view_flag

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class _FakeWinReg:
    HKEY_CURRENT_USER = 1
    HKEY_LOCAL_MACHINE = 2
    KEY_READ = 0x20019
    KEY_WOW64_64KEY = 0x0100
    KEY_WOW64_32KEY = 0x0200

    def __init__(self, views: dict[tuple[int, int], dict[str, object]]):
        self._views = views

    def OpenKey(self, key_or_hive, subkey: str, _res: int = 0, access: int = 0):
        view_flag = self.KEY_WOW64_32KEY if (access & self.KEY_WOW64_32KEY) else self.KEY_WOW64_64KEY
        if isinstance(key_or_hive, _FakeRegKey):
            if subkey not in key_or_hive._tree:
                raise OSError(f"Missing subkey {subkey}")
            child = key_or_hive._tree[subkey]
            if isinstance(child, Exception):
                raise child
            return _FakeRegKey(child, key_or_hive.view_flag)  # type: ignore[arg-type]

        root = self._views.get((key_or_hive, view_flag))
        if root is None:
            raise OSError("Registry view unavailable")

        prefix = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
        if subkey == prefix:
            return _FakeRegKey(root, view_flag)
        if subkey.startswith(prefix + "\\"):
            child_name = subkey[len(prefix) + 1 :]
            if child_name not in root:
                raise OSError(f"Missing subkey {child_name}")
            child = root[child_name]
            if isinstance(child, Exception):
                raise child
            return _FakeRegKey(child, view_flag)  # type: ignore[arg-type]
        raise OSError(f"Unknown key {subkey}")

    def QueryInfoKey(self, key: _FakeRegKey):
        return (len(key._tree), 0, 0)

    def EnumKey(self, key: _FakeRegKey, index: int):
        return list(key._tree.keys())[index]

    def QueryValueEx(self, key: _FakeRegKey, value_name: str):
        if value_name not in key._tree:
            raise OSError("Missing value")
        return key._tree[value_name], 1


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"MZ")
    return path


class AppDiscoveryUnitTests(unittest.TestCase):
    def test_start_menu_discovery_and_broken_shortcut_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            user_sm = root / "user_sm"
            common_sm = root / "common_sm"
            user_sm.mkdir()
            common_sm.mkdir()

            good_exe = _touch(root / "apps" / "FooApp.exe")
            discord_update = _touch(root / "Discord" / "Update.exe")
            _touch(root / "Discord" / "app-1.0.1" / "Discord.exe")

            good_lnk = user_sm / "Foo App.lnk"
            discord_lnk = user_sm / "Discord.lnk"
            corrupt_lnk = user_sm / "Corrupt.lnk"
            missing_lnk = common_sm / "StaleApp.lnk"
            doc_lnk = common_sm / "User Manual.lnk"
            for p in (good_lnk, discord_lnk, corrupt_lnk, missing_lnk, doc_lnk):
                p.write_bytes(b"LNK")
            (user_sm / "Website.url").write_text("[InternetShortcut]\nURL=https://example.com\n", encoding="utf-8")

            def fake_resolver(lnk: Path) -> RawShortcutInfo:
                if lnk == corrupt_lnk:
                    raise RuntimeError("Corrupt COM shortcut")
                if lnk == good_lnk:
                    return RawShortcutInfo(lnk, "Foo App", str(good_exe), "--source-shortcut-location=start-menu")
                if lnk == discord_lnk:
                    return RawShortcutInfo(lnk, "Discord", str(discord_update), "--processStart Discord.exe")
                if lnk == missing_lnk:
                    return RawShortcutInfo(lnk, "StaleApp", str(root / "missing.exe"), "")
                return RawShortcutInfo(lnk, "User Manual", str(root / "manual.pdf"), "")

            raw_items, scan_errors = scan_start_menu(
                roots=[(SOURCE_START_MENU_USER, user_sm), (SOURCE_START_MENU_COMMON, common_sm)],
                lnk_resolver=fake_resolver,
            )
            self.assertEqual(scan_errors, [])
            self.assertEqual(len(raw_items), 5)

            engine = AppDiscoveryEngine(
                start_menu_scanner=lambda: (raw_items, scan_errors),
                apps_folder_scanner=lambda: ([], []),
                app_paths_scanner=lambda: ([], []),
                core_provider=lambda: [],
                system_provider=lambda: [],
            )
            catalog = engine.discover(use_cache=False)

            foo_res = catalog.resolve_alias("foo app")
            self.assertEqual(foo_res.status, "matched")
            self.assertEqual(foo_res.entry.executable_path, good_exe)
            self.assertEqual(foo_res.entry.launch_args, ())
            self.assertEqual(foo_res.entry.shortcut_path, good_lnk)

            discord_res = catalog.resolve_alias("discord")
            self.assertEqual(discord_res.status, "matched")
            self.assertEqual(discord_res.entry.executable_path, discord_update)
            self.assertEqual(discord_res.entry.launch_args, ("--processStart", "Discord.exe"))

            self.assertEqual(catalog.resolve_alias("staleapp").status, "not_found")
            self.assertEqual(catalog.resolve_alias("corrupt").status, "not_found")
            self.assertEqual(catalog.resolve_alias("user manual").status, "not_found")

    def test_apps_folder_and_aumid_activation_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vlc_exe = _touch(root / "VideoLAN" / "vlc.exe")
            discord_update = _touch(root / "Discord" / "Update.exe")

            af_items = [
                RawAppsFolderItem("WhatsApp", "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App", ""),
                RawAppsFolderItem("Spotify", "SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify", ""),
                RawAppsFolderItem("VLC media player", r"{6D809377}\vlc.exe", str(vlc_exe)),
                RawAppsFolderItem("VLC media player - reset preferences and cache files", "Microsoft.AutoGenerated.{1}", str(vlc_exe)),
                RawAppsFolderItem("Discord", "com.squirrel.Discord.Discord", str(discord_update)),
                RawAppsFolderItem("Steam Support Center", "https://support.steampowered.com/", ""),
                RawAppsFolderItem("7-Zip Help", r"{6D809377}\7-zip.chm", str(root / "7-zip.chm")),
            ]

            engine = AppDiscoveryEngine(
                start_menu_scanner=lambda: ([], []),
                apps_folder_scanner=lambda: (af_items, []),
                app_paths_scanner=lambda: ([], []),
                core_provider=lambda: [],
                system_provider=lambda: [],
            )
            catalog = engine.discover(use_cache=False)

            wa = catalog.resolve_alias("whatsapp")
            self.assertEqual(wa.status, "matched")
            self.assertEqual(wa.entry.launch_method, "aumid")
            self.assertIsNone(wa.entry.executable_path)
            self.assertEqual(wa.entry.aumid, "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App")

            sp = catalog.resolve_alias("spotify")
            self.assertEqual(sp.status, "matched")
            self.assertEqual(sp.entry.launch_method, "aumid")

            vlc = catalog.resolve_alias("vlc")
            self.assertEqual(vlc.status, "matched")
            self.assertEqual(vlc.entry.launch_method, "executable")
            self.assertEqual(vlc.entry.executable_path, vlc_exe)

            self.assertEqual(catalog.resolve_alias("steam support center").status, "not_found")
            self.assertEqual(catalog.resolve_alias("7-zip help").status, "not_found")

            # AUMID activation validation works cleanly via injected mock without launching apps
            activated: list[tuple[str, str | None]] = []
            pid = activate_aumid(
                wa.entry.aumid,
                activator_fn=lambda aumid, args: (activated.append((aumid, args)) or 4242),
            )
            self.assertEqual(pid, 4242)
            self.assertEqual(activated, [("5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App", None)])

            for bad_aumid in ("https://evil.example", "App && calc.exe", "App;cmd", ""):
                self.assertFalse(is_valid_aumid(bad_aumid))
                with self.assertRaises(ValueError):
                    activate_aumid(bad_aumid, activator_fn=lambda *_a: 1)

    def test_registry_32_and_64_views_and_security_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app64 = _touch(root / "prog64" / "windsurf.exe")
            app32 = _touch(root / "prog32" / "legacy32.exe")
            blocked_cmd = _touch(root / "win" / "cmd.exe")
            blocked_ps = _touch(root / "win" / "powershell.exe")
            blocked_uninst = _touch(root / "foo" / "uninstall.exe")

            probed_paths: list[Path] = []

            def spy_exists(p: Path) -> bool:
                probed_paths.append(p)
                return p.is_file()

            fake_reg = _FakeWinReg(
                {
                    (_FakeWinReg.HKEY_CURRENT_USER, _FakeWinReg.KEY_WOW64_64KEY): {
                        "windsurf.exe": {"": f'"{app64}"'},
                        "chatgpt.exe": {"": r"C:\Program Files\WindowsApps\OpenAI.ChatGPT_1.0_x64__tag\ChatGPT.exe"},
                        "inaccessible.exe": PermissionError("Access denied"),
                    },
                    (_FakeWinReg.HKEY_LOCAL_MACHINE, _FakeWinReg.KEY_WOW64_64KEY): {
                        "warrantyviewer.exe": {"": 'cmd.exe /c "start lenovo-companion:PARAM"'},
                        "cmd.exe": {"": str(blocked_cmd)},
                        "dfshim.dll": {"": str(root / "dfshim.dll")},
                        "broken.exe": {"": str(root / "nonexistent.exe")},
                    },
                    (_FakeWinReg.HKEY_LOCAL_MACHINE, _FakeWinReg.KEY_WOW64_32KEY): {
                        "legacy32.exe": {"": str(app32)},
                        "powershell.exe": {"": str(blocked_ps)},
                        "uninstall.exe": {"": str(blocked_uninst)},
                    },
                }
            )
            reg_items, reg_errors = scan_registry_app_paths(reg_module=fake_reg)
            self.assertEqual(reg_errors, [])
            self.assertTrue(any(r.view_bits == 32 and r.key_name == "legacy32.exe" for r in reg_items))

            engine = AppDiscoveryEngine(
                start_menu_scanner=lambda: ([], []),
                apps_folder_scanner=lambda: ([], []),
                app_paths_scanner=lambda: (reg_items, reg_errors),
                core_provider=lambda: [],
                system_provider=lambda: [],
                file_exists_fn=spy_exists,
            )
            catalog = engine.discover(use_cache=False)

            self.assertEqual(catalog.resolve_alias("windsurf").status, "matched")
            self.assertEqual(catalog.resolve_alias("legacy32").status, "matched")
            for blocked in ("warrantyviewer", "cmd", "powershell", "uninstall", "chatgpt", "dfshim", "broken"):
                self.assertEqual(catalog.resolve_alias(blocked).status, "not_found", blocked)

            # Must NEVER touch protected WindowsApps directory on disk
            self.assertFalse(any("windowsapps" in str(p).lower() for p in probed_paths))

    def test_duplicate_merging_multiple_installs_and_ambiguous_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chrome_exe = _touch(root / "chrome" / "chrome.exe")
            antigravity_exe = _touch(root / "ag" / "Antigravity.exe")
            vscode_user = _touch(root / "user" / "Code.exe")
            vscode_sys = _touch(root / "sys" / "Code.exe")
            discord_update = _touch(root / "Discord" / "Update.exe")
            _touch(root / "Discord" / "app-1.0.2" / "Discord.exe")
            explorer_exe = _touch(root / "win" / "explorer.exe")

            engine = AppDiscoveryEngine(
                core_provider=lambda: [
                    ("core:chrome", "Google Chrome", (chrome_exe,), ("chrome", "google chrome")),
                ],
                system_provider=lambda: [
                    ("system:explorer", "File Explorer", (explorer_exe,), ("file explorer", "explorer")),
                ],
                apps_folder_scanner=lambda: (
                    [
                        RawAppsFolderItem("Antigravity", "Google.Antigravity", str(antigravity_exe)),
                        RawAppsFolderItem("Antigravity", "electron.app.Antigravity", str(antigravity_exe)),
                        RawAppsFolderItem("Discord", "com.squirrel.Discord.Discord", str(discord_update)),
                        RawAppsFolderItem("Visual Studio Code", "Microsoft.VisualStudioCode", str(vscode_user)),
                        RawAppsFolderItem("Photos", "Microsoft.Windows.Photos_8wekyb3d8bbwe!App", ""),
                        RawAppsFolderItem("Photos", "Microsoft.OneDrive.Photos_8wekyb3d8bbwe!OneDrive.App", ""),
                    ],
                    [],
                ),
                start_menu_scanner=lambda: (
                    [
                        (SOURCE_START_MENU_COMMON, RawShortcutInfo(root / "Google Chrome.lnk", "Google Chrome", str(chrome_exe), "")),
                        (SOURCE_START_MENU_USER, RawShortcutInfo(root / "Discord.lnk", "Discord", str(discord_update), "--processStart Discord.exe")),
                        (SOURCE_START_MENU_COMMON, RawShortcutInfo(root / "Visual Studio Code.lnk", "Visual Studio Code", str(vscode_sys), "")),
                    ],
                    [],
                ),
                app_paths_scanner=lambda: (
                    [
                        RawRegistryAppPath("chrome.exe", str(chrome_exe), SOURCE_APP_PATHS_HKLM, 64),
                    ],
                    [],
                ),
            )
            catalog = engine.discover(use_cache=False)

            # Chrome merged across core + start_menu + app_paths cleanly
            chrome = catalog.resolve_alias("chrome")
            self.assertEqual(chrome.status, "matched")
            self.assertEqual(chrome.entry.source, SOURCE_CORE_BUILTIN)
            self.assertEqual(
                chrome.entry.sources_seen,
                (SOURCE_CORE_BUILTIN, SOURCE_START_MENU_COMMON, SOURCE_APP_PATHS_HKLM),
            )

            # Antigravity collapsed dual AUMIDs pointing to same executable
            ag = catalog.resolve_alias("antigravity")
            self.assertEqual(ag.status, "matched")
            self.assertEqual(ag.entry.executable_path, antigravity_exe)

            # Discord Squirrel merged across AppsFolder & Start Menu into single AUMID entry
            discord = catalog.resolve_alias("discord")
            self.assertEqual(discord.status, "matched")
            self.assertEqual(discord.entry.launch_method, "aumid")
            self.assertEqual(discord.entry.sources_seen, (SOURCE_APPS_FOLDER, SOURCE_START_MENU_USER))

            # Multiple installs of VS Code remain explicitly ambiguous (never guessed silently)
            self.assertTrue(catalog.is_ambiguous("visual studio code"))
            self.assertTrue(catalog.is_ambiguous("vs code"))
            vsc = catalog.resolve_alias("visual studio code")
            self.assertEqual(vsc.status, "ambiguous")
            self.assertIsNone(vsc.entry)
            self.assertEqual(len(vsc.candidates), 2)

            # Different apps sharing "Photos" remain explicitly ambiguous
            photos = catalog.resolve_alias("photos")
            self.assertEqual(photos.status, "ambiguous")
            self.assertIsNone(photos.entry)
            self.assertEqual(len(photos.candidates), 2)

            self.assertGreaterEqual(catalog.stats.duplicates_merged, 4)

    def test_discovery_failure_isolation_and_caching(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            notepad_exe = _touch(root / "notepad.exe")
            calls = {"count": 0}

            def counting_af():
                calls["count"] += 1
                return [], ["AppsFolder timeout"]

            engine = AppDiscoveryEngine(
                core_provider=lambda: [("core:notepad", "Notepad", (notepad_exe,), ("notepad",))],
                system_provider=lambda: [],
                apps_folder_scanner=counting_af,
                start_menu_scanner=lambda: ([], ["Start Menu permission warning"]),
                app_paths_scanner=lambda: ([], ["HKLM denied"]),
                cache_ttl_seconds=60.0,
            )

            first = engine.discover(use_cache=True)
            second = engine.discover(use_cache=True)
            self.assertEqual(calls["count"], 1)
            self.assertIs(first, second)
            self.assertEqual(first.resolve_alias("notepad").status, "matched")
            self.assertEqual(len(first.stats.errors), 3)

            third = engine.discover(use_cache=True, refresh=True)
            self.assertEqual(calls["count"], 2)
            self.assertIsNot(first, third)

    def test_exe_and_shortcut_argument_security_validators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app_exe = _touch(root / "good.exe")
            for bad_exe in ("cmd.exe", "powershell.exe", "wscript.exe", "mshta.exe", "rundll32.exe", "msiexec.exe"):
                _touch(root / bad_exe)
                resolved, reason = validate_exe_path(str(root / bad_exe))
                self.assertIsNone(resolved, bad_exe)
                self.assertIn("blocked_shell_interpreter", reason or "")

            for unsafe_args in (
                "/c calc.exe",
                "-EncodedCommand AAA=",
                "--foo && dir",
                "script.bat",
                "https://evil.example",
                "--reset-config",
            ):
                args, err = validate_shortcut_arguments(app_exe, unsafe_args)
                self.assertEqual(args, ())
                self.assertIsNotNone(err, unsafe_args)

            safe_args, safe_err = validate_shortcut_arguments(app_exe, "/name Microsoft.AdministrativeTools")
            self.assertIsNone(safe_err)
            self.assertEqual(safe_args, ("/name", "Microsoft.AdministrativeTools"))

    def test_real_readonly_windows_discovery_invariants(self):
        from app_discovery import SHELL_INTERPRETER_NAMES, discover_applications, resolve_lnk_com

        bad_info = resolve_lnk_com(Path(r"C:\definitely_missing_shortcut_12345.lnk"))
        self.assertEqual(bad_info.target_path, "")
        self.assertIsNotNone(bad_info.error)

        catalog = discover_applications(use_cache=False)
        self.assertEqual(catalog.stats.errors, ())
        self.assertGreater(catalog.stats.total_catalog_entries, 10)
        for core_query in ("chrome", "notepad", "calculator", "file explorer", "task manager"):
            self.assertEqual(catalog.resolve_alias(core_query).status, "matched", core_query)

        # Ensure zero catalog entries ever resolve to a blocked shell/script interpreter
        for entry in catalog.entries:
            if entry.executable_path is not None:
                self.assertNotIn(entry.executable_path.name.lower(), SHELL_INTERPRETER_NAMES)

    def test_user_and_system_vscode_installs_are_distinguishable_without_merging(self):
        from app_discovery import describe_install_scope, format_entry_distinction

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vscode_user = _touch(root / "Users" / "rishi" / "AppData" / "Local" / "Programs" / "Microsoft VS Code" / "Code.exe")
            vscode_sys = _touch(root / "Program Files" / "Microsoft VS Code" / "Code.exe")

            engine = AppDiscoveryEngine(
                core_provider=lambda: [],
                system_provider=lambda: [],
                apps_folder_scanner=lambda: (
                    [RawAppsFolderItem("Visual Studio Code", "Microsoft.VisualStudioCode", str(vscode_user))],
                    [],
                ),
                start_menu_scanner=lambda: (
                    [
                        (SOURCE_START_MENU_USER, RawShortcutInfo(root / "Visual Studio Code.lnk", "Visual Studio Code", str(vscode_user), "")),
                        (SOURCE_START_MENU_COMMON, RawShortcutInfo(root / "System VS Code.lnk", "Visual Studio Code", str(vscode_sys), "")),
                    ],
                    [],
                ),
                app_paths_scanner=lambda: ([], []),
            )
            catalog = engine.discover(use_cache=False)

            # Same executable (AppsFolder + User Start Menu) merges cleanly; User vs System stays separate
            amb = catalog.resolve_alias("visual studio code")
            self.assertEqual(amb.status, "ambiguous")
            self.assertEqual(len(amb.candidates), 2)
            self.assertEqual(
                {describe_install_scope(c) for c in amb.candidates},
                {"user", "system"},
            )
            labels = [format_entry_distinction(c) for c in amb.candidates]
            self.assertTrue(any("User install" in lbl for lbl in labels))
            self.assertTrue(any("System install" in lbl for lbl in labels))

            # Explicit scoped aliases resolve unambiguously
            user_res = catalog.resolve_alias("visual studio code user install")
            self.assertEqual(user_res.status, "matched")
            self.assertIsNotNone(user_res.entry)
            self.assertEqual(user_res.entry.executable_path, vscode_user.resolve())

            sys_res = catalog.resolve_alias("vs code system")
            self.assertEqual(sys_res.status, "matched")
            self.assertIsNotNone(sys_res.entry)
            self.assertEqual(sys_res.entry.executable_path, vscode_sys.resolve())


if __name__ == "__main__":
    unittest.main()
