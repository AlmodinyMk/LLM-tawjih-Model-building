"""Tests for hw bios, hw sensors and hw vram (tawjihlib/sysinfo.py): read
from stand-in /sys trees and a stand-in Windows registry, then on the real
machine only to see that nothing breaks."""

import json
import struct
import tempfile
import unittest
from datetime import date
from pathlib import Path

from test_tawjih import Base, tawjih

TODAY = date(2026, 12, 14)
ATTR = b"\x07\x00\x00\x00"          # EFI variable attributes


def efivar(d, name, data):
    v = d / "efivars"
    v.mkdir(parents=True, exist_ok=True)
    (v / ("%s-%s" % (name, tawjih.EFI_GLOBAL))).write_bytes(ATTR + data)


def load_option(desc, active=True):
    return struct.pack("<IH", 1 if active else 0, 4) + \
        desc.encode("utf-16-le") + b"\0\0" + b"\x7f\xff\x04\x00"


class Fixture:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dmi = self.root / "dmi"
        self.efi = self.root / "efi"
        self.tpm = self.root / "tpm"
        self.dmi.mkdir()

    def dmi_set(self, **kv):
        for k, v in kv.items():
            (self.dmi / k).write_text(v + "\n", encoding="utf-8")

    def read(self):
        return tawjih.read_firmware_linux(str(self.dmi), str(self.efi),
                                          str(self.tpm))

    def close(self):
        self.tmp.cleanup()


class TestFirmware(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()

    def tearDown(self):
        self.fx.close()

    def desktop(self):
        self.fx.dmi_set(sys_vendor="ASUS", product_name="System Product Name",
                        board_vendor="ASUSTeK COMPUTER INC.",
                        board_name="PRIME B550M-A", bios_vendor="American "
                        "Megatrends Inc.", bios_version="2803",
                        bios_date="08/12/2020", chassis_type="3")
        efivar(self.fx.efi, "SecureBoot", b"\x01")
        efivar(self.fx.efi, "SetupMode", b"\x00")
        efivar(self.fx.efi, "BootCurrent", struct.pack("<H", 1))
        efivar(self.fx.efi, "BootOrder", struct.pack("<2H", 1, 0))
        efivar(self.fx.efi, "Boot0001", load_option("ubuntu"))
        efivar(self.fx.efi, "Boot0000", load_option("Windows Boot Manager",
                                                    active=False))
        (self.fx.tpm / "tpm0").mkdir(parents=True)
        (self.fx.tpm / "tpm0" / "tpm_version_major").write_text("2\n")

    def test_reads_uefi_desktop(self):
        self.desktop()
        info = self.fx.read()
        self.assertEqual(info["board"]["name"], "PRIME B550M-A")
        self.assertEqual(info["firmware_mode"], "uefi")
        self.assertIs(info["secure_boot"], True)
        self.assertIs(info["setup_mode"], False)
        self.assertEqual(info["tpm"], {"present": True, "version": "2.0"})
        self.assertEqual(info["boot"]["order"], ["0001", "0000"])
        self.assertEqual(info["boot"]["current"], "0001")
        self.assertEqual(info["boot"]["entries"][1],
                         {"id": "0000", "description": "Windows Boot Manager",
                          "active": False})
        self.assertEqual(info["chassis"]["type"], 3)

    def test_explains_desktop(self):
        self.desktop()
        f = {x["topic"]: x for x in tawjih.explain_firmware(
            self.fx.read(), TODAY)}
        self.assertEqual(f["bios"]["level"], "note")      # from 2020
        self.assertIn("6 years", f["bios"]["advice"])
        self.assertIn("hw firmware check", f["bios"]["advice"])
        self.assertEqual(f["secure boot"]["value"], "on")
        self.assertEqual(f["tpm"]["value"], "2.0")
        self.assertEqual(f["chassis"]["value"], "desktop")
        self.assertIn("*0001 ubuntu", f["boot order"]["value"])
        self.assertIn(" 0000 Windows Boot Manager (inactive)",
                      f["boot order"]["value"])
        # "System Product Name" is a placeholder the maker left
        self.assertIn("product", f["unset fields"]["value"])
        self.assertNotIn("setup mode", f)

    def test_virtual_machine_and_legacy(self):
        self.fx.dmi_set(sys_vendor="QEMU", product_name="Standard PC (Q35 + "
                        "ICH9, 2009)", bios_vendor="SeaBIOS",
                        bios_version="1.15.0-1", bios_date="04/01/2014",
                        board_name="Default string")
        info = self.fx.read()
        self.assertEqual(info["firmware_mode"], "legacy")
        self.assertIsNone(info["secure_boot"])
        f = {x["topic"]: x for x in tawjih.explain_firmware(info, TODAY)}
        self.assertIn("QEMU", f["computer"]["meaning"])
        self.assertEqual(f["bios"]["level"], "info")      # no age advice
        self.assertEqual(f["firmware mode"]["value"], "legacy BIOS")
        self.assertNotIn("secure boot", f)
        self.assertIn("board", f["unset fields"]["value"])

    def test_setup_mode_warns(self):
        self.desktop()
        efivar(self.fx.efi, "SetupMode", b"\x01")
        efivar(self.fx.efi, "SecureBoot", b"\x00")
        f = {x["topic"]: x for x in tawjih.explain_firmware(
            self.fx.read(), TODAY)}
        self.assertEqual(f["setup mode"]["level"], "warn")
        self.assertEqual(f["secure boot"]["value"], "off")

    def test_nothing_readable(self):
        self.fx.dmi.rmdir()
        info = self.fx.read()
        self.assertIsNone(info["firmware_mode"])
        f = tawjih.explain_firmware(info, TODAY)
        self.assertEqual([x["topic"] for x in f], ["not read"])

    def test_windows_registry(self):
        reg = {("HARDWARE\\DESCRIPTION\\System\\BIOS", "BIOSVendor"):
               "Dell Inc.",
               ("HARDWARE\\DESCRIPTION\\System\\BIOS", "BIOSVersion"):
               "1.21.0",
               ("HARDWARE\\DESCRIPTION\\System\\BIOS", "BIOSReleaseDate"):
               "03/05/2025",
               ("HARDWARE\\DESCRIPTION\\System\\BIOS", "SystemManufacturer"):
               "Dell Inc.",
               ("HARDWARE\\DESCRIPTION\\System\\BIOS", "SystemProductName"):
               "XPS 15 9530",
               ("HARDWARE\\DESCRIPTION\\System\\BIOS", "BIOSMajorRelease"): 1,
               ("HARDWARE\\DESCRIPTION\\System\\BIOS", "BIOSMinorRelease"):
               21,
               ("SYSTEM\\CurrentControlSet\\Control", "PEFirmwareType"): 2,
               ("SYSTEM\\CurrentControlSet\\Control\\SecureBoot\\State",
                "UEFISecureBootEnabled"): 1}
        info = tawjih.read_firmware_windows(lambda p, n: reg.get((p, n)))
        self.assertEqual(info["bios"]["release"], "1.21")
        self.assertEqual(info["firmware_mode"], "uefi")
        self.assertIs(info["secure_boot"], True)
        self.assertIsNone(info["tpm"])
        f = {x["topic"]: x for x in tawjih.explain_firmware(info, TODAY)}
        self.assertEqual(f["bios"]["level"], "info")      # under 3 years
        self.assertEqual(f["computer"]["value"], "Dell Inc. XPS 15 9530")

    def test_load_option(self):
        self.assertEqual(tawjih.parse_load_option(load_option("disk", False)),
                         (False, "disk"))
        self.assertEqual(tawjih.parse_load_option(b""), (None, None))


class TestSensors(unittest.TestCase):
    def test_hwmon_and_judging(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "hwmon0"
            d.mkdir()
            for name, val in (("name", "coretemp"), ("temp1_input", "96000"),
                              ("temp1_label", "Package id 0"),
                              ("temp1_crit", "100000"),
                              ("temp2_input", "41000"),
                              ("power1_average", "45500000"),
                              ("fan1_input", "1200")):
                (d / name).write_text(val + "\n")
            got = tawjih.read_hwmon(t)
        temps = [s for s in got if s["kind"] == "temperature"]
        self.assertEqual(temps[0]["label"], "Package id 0")
        self.assertEqual(temps[0]["value"], 96.0)
        self.assertEqual(temps[0]["critical"], 100.0)
        self.assertEqual(temps[1]["label"], "temp2")
        self.assertIn({"kind": "power", "chip": "coretemp",
                       "label": "power1_average", "value": 45.5,
                       "unit": "W"}, got)
        self.assertIn(1200, [s["value"] for s in got if s["kind"] == "fan"])
        warn = tawjih.judge_sensors({"sensors": got, "gpus": []})
        self.assertEqual(len(warn), 1)
        self.assertIn("Package id 0", warn[0])

    def test_gpu_rows(self):
        rows = tawjih.parse_gpu_sensors(
            "0, NVIDIA H100 80GB HBM3, 88, 698.50, 700.00, 1980, 1980, "
            "[N/A], 100\n1, NVIDIA H100 80GB HBM3, 40, 70.1, 700.00, 345, "
            "1980, [N/A], 0\n")
        self.assertEqual(rows[0]["temperature"], 88.0)
        self.assertIsNone(rows[0]["fan"])
        warn = tawjih.judge_sensors({"sensors": [], "gpus": rows})
        self.assertEqual(len(warn), 2)              # hot, and at power limit
        self.assertTrue(all("GPU 0" in w for w in warn))


class TestVram(unittest.TestCase):
    def test_estimate(self):
        e = tawjih.estimate_vram(8e9, "bf16", 32, 8, 128, 8192, 1)
        self.assertEqual(e["parts"]["weights"], 16e9)
        self.assertEqual(e["parts"]["kv_cache"],
                         2 * 32 * 8 * 128 * 2 * 8192)
        self.assertAlmostEqual(e["parts"]["overhead"],
                               0.1 * (16e9 + e["parts"]["kv_cache"]))
        q = tawjih.estimate_vram(8e9, "int4")
        self.assertEqual(q["parts"]["weights"], 4e9)
        self.assertNotIn("kv_cache", q["parts"])
        t = tawjih.estimate_vram(1e9, "bf16", train=True)
        self.assertEqual(t["parts"]["weights"] +
                         t["parts"]["gradients_and_adam"], 16e9)
        with self.assertRaises(ValueError):
            tawjih.estimate_vram(1e9, "fp64")

    def test_parse_count(self):
        self.assertEqual(tawjih.parse_count("7B"), 7e9)
        self.assertEqual(tawjih.parse_count("350m"), 350e6)
        self.assertEqual(tawjih.parse_count("1.5e9"), 1.5e9)
        with self.assertRaises(ValueError):
            tawjih.parse_count("big")

    def test_fit(self):
        g = 2 ** 30
        est = {"total": 60 * g, "per_gpu_fixed": g // 2}
        gpus = [{"index": 0, "free": 79 * g}, {"index": 1, "free": 45 * g},
                {"index": 2, "free": 39 * g}]
        self.assertEqual(tawjih.fit_gpus(est, gpus)["alone"], [0])
        est["total"] = 150 * g
        fit = tawjih.fit_gpus(est, gpus)
        self.assertEqual(fit["alone"], [])
        self.assertIsNone(fit["split_over"])       # 50 GiB each: no
        est["total"] = 100 * g                     # 50.5 > 45, 33.8 < 39
        self.assertEqual(tawjih.fit_gpus(est, gpus)["split_over"], 3)
        est["total"] = 80 * g                      # 40.5 on each of two
        self.assertEqual(tawjih.fit_gpus(est, gpus)["split_over"], 2)


class TestHwCli(Base):
    def test_vram_params_and_architecture(self):
        code, out, err = self.cli("hw", "vram", "--params", "7B", "--json")
        self.assertEqual(code, 0, err)
        d = json.loads(out)
        self.assertEqual(d["parts"]["weights"], 14e9)
        self.cli("arch", "create", "Tiny", "--preset", "tiny")
        code, out, err = self.cli("hw", "vram", "1", "--precision", "int8")
        self.assertEqual(code, 0, err)
        self.assertIn("kv cache", out)
        self.assertIn("assumptions:", out)
        self.cli("new", "Plain")
        code, _, err = self.cli("hw", "vram", "2")
        self.assertNotEqual(code, 0)
        self.assertIn("not an architecture", err)
        self.assertNotEqual(self.cli("hw", "vram")[0], 0)

    def test_bios_and_sensors_on_this_machine(self):
        # whatever this machine shows, it reads without failing or writing
        code, out, err = self.cli("hw", "bios", "--json", "--save")
        self.assertEqual(code, 0, err)
        d = json.loads(out)
        self.assertEqual(d["schema"], "tawjih.firmware.v1")
        self.assertTrue((self.root / "hardware" / "bios.json").is_file())
        code, out, err = self.cli("hw", "bios")
        self.assertEqual(code, 0, err)
        code, out, err = self.cli("hw", "sensors", "--json")
        self.assertEqual(code, 0, err)
        self.assertIn("warnings", json.loads(out))

    def test_probe_has_swap(self):
        code, out, err = self.cli("hw", "probe", "--json")
        self.assertEqual(code, 0, err)
        self.assertIn("swap_total_bytes", json.loads(out)["memory"])


if __name__ == "__main__":
    unittest.main()
