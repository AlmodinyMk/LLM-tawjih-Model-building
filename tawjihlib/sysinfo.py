"""What the machine says about itself, read only: the firmware (BIOS or
UEFI, the board, Secure Boot, the TPM, the boot entries) with what each
reading means; temperatures, power and fans; and how much GPU memory a model
would need. Used by `tawjih hw bios`, `hw sensors` and `hw vram`.

Nothing here writes to the firmware, the board or any setting. Linux is read
from /sys (no root needed for most of it); Windows from the registry, which
any user can read. What cannot be read is reported as null, with why, and
never guessed.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import os
import re
import shutil
import struct
import subprocess
import time
from datetime import date
from pathlib import Path

EFI_GLOBAL = "8be4df61-93ca-11d2-aa0d-e98c0d24c3e2"
DMI_FIELDS = ("sys_vendor", "product_name", "product_version",
              "board_vendor", "board_name", "board_version", "bios_vendor",
              "bios_version", "bios_date", "bios_release",
              "ec_firmware_release", "chassis_type", "chassis_vendor")
# SMBIOS chassis types (DMTF DSP0134, 7.4.1)
CHASSIS = {1: "other", 2: "unknown", 3: "desktop", 4: "low-profile desktop",
           5: "pizza box", 6: "mini tower", 7: "tower", 8: "portable",
           9: "laptop", 10: "notebook", 11: "hand held", 12: "docking station",
           13: "all in one", 14: "sub notebook", 15: "space-saving",
           16: "lunch box", 17: "main server chassis", 18: "expansion chassis",
           19: "sub chassis", 20: "bus expansion chassis",
           21: "peripheral chassis", 22: "RAID chassis",
           23: "rack mount chassis", 24: "sealed-case PC",
           25: "multi-system chassis", 26: "compact PCI", 27: "advanced TCA",
           28: "blade", 29: "blade enclosure", 30: "tablet",
           31: "convertible", 32: "detachable", 33: "IoT gateway",
           34: "embedded PC", 35: "mini PC", 36: "stick PC"}
PLACEHOLDERS = {"to be filled by o.e.m.", "default string", "not applicable",
                "system product name", "system manufacturer", "o.e.m.",
                "not specified", "none", "0123456789", "base board product",
                "type1productconfigid", "x.x", "123456789", ""}
VIRTUAL = (("qemu", "QEMU"), ("kvm", "KVM"), ("vmware", "VMware"),
           ("virtualbox", "VirtualBox"), ("innotek", "VirtualBox"),
           ("xen", "Xen"), ("bochs", "Bochs"), ("parallels", "Parallels"),
           ("amazon ec2", "Amazon EC2"), ("google compute engine",
                                          "Google Compute Engine"),
           ("virtual machine", "Hyper-V or Azure"), ("openstack",
                                                     "OpenStack"))


def _text(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _bytes(path):
    try:
        return Path(path).read_bytes()
    except OSError:
        return None


def _efivar(efi_dir, name, guid=EFI_GLOBAL):
    """An EFI variable's data, without its 4 attribute bytes; None when
    absent or unreadable."""
    raw = _bytes(Path(efi_dir) / "efivars" / ("%s-%s" % (name, guid)))
    return raw[4:] if raw and len(raw) > 4 else None


def parse_load_option(data):
    """An EFI_LOAD_OPTION: (active, description)."""
    if not data or len(data) < 6:
        return None, None
    attrs = struct.unpack_from("<I", data, 0)[0]
    desc = data[6:]
    end = 0
    while end + 1 < len(desc) and desc[end:end + 2] != b"\0\0":
        end += 2
    return bool(attrs & 1), desc[:end].decode("utf-16-le", "replace")


def read_firmware_linux(dmi_dir="/sys/class/dmi/id",
                        efi_dir="/sys/firmware/efi", tpm_dir="/sys/class/tpm"):
    """The firmware as Linux shows it in /sys; None for what is not there."""
    dmi = {k: _text(Path(dmi_dir) / k) for k in DMI_FIELDS}
    unreadable = [k for k in DMI_FIELDS
                  if dmi[k] is None and (Path(dmi_dir) / k).exists()]
    if not Path(dmi_dir).is_dir():
        unreadable.append("%s is missing: no firmware tables are shown "
                          "here (a container or a sandbox)" % dmi_dir)
    uefi = Path(efi_dir).is_dir()
    sb = _efivar(efi_dir, "SecureBoot") if uefi else None
    setup = _efivar(efi_dir, "SetupMode") if uefi else None
    boot = None
    if uefi:
        cur = _efivar(efi_dir, "BootCurrent")
        order = _efivar(efi_dir, "BootOrder")
        ids = ["%04X" % x for x in struct.unpack(
            "<%dH" % (len(order) // 2), order[:len(order) // 2 * 2])] \
            if order else []
        entries = []
        for i in ids:
            active, desc = parse_load_option(_efivar(efi_dir, "Boot" + i))
            entries.append({"id": i, "description": desc, "active": active})
        boot = {"current": "%04X" % struct.unpack("<H", cur[:2])[0]
                if cur and len(cur) >= 2 else None,
                "order": ids, "entries": entries}
        if not ids and Path(efi_dir, "efivars").is_dir():
            unreadable.append("boot entries")
    tpms = sorted(Path(tpm_dir).glob("tpm[0-9]*")) if Path(
        tpm_dir).is_dir() else []
    tpm = None
    if tpms:
        major = _text(tpms[0] / "tpm_version_major")
        tpm = {"present": True,
               "version": "2.0" if major == "2" else "1.2" if major == "1"
               else None}
    elif Path(tpm_dir).is_dir():
        tpm = {"present": False, "version": None}
    ctype = dmi.get("chassis_type")
    return {
        "source": "linux /sys",
        "system": {"vendor": dmi["sys_vendor"], "product": dmi["product_name"],
                   "version": dmi["product_version"]},
        "board": {"vendor": dmi["board_vendor"], "name": dmi["board_name"],
                  "version": dmi["board_version"]},
        "bios": {"vendor": dmi["bios_vendor"], "version": dmi["bios_version"],
                 "date": dmi["bios_date"], "release": dmi["bios_release"],
                 "ec_release": dmi["ec_firmware_release"]},
        "chassis": {"type": int(ctype) if ctype and ctype.isdigit() else None,
                    "vendor": dmi["chassis_vendor"]},
        "firmware_mode": "uefi" if uefi else ("legacy" if Path(
            dmi_dir).is_dir() else None),
        "secure_boot": bool(sb[0]) if sb else None,
        "setup_mode": bool(setup[0]) if setup else None,
        "tpm": tpm,
        "boot": boot,
        "unreadable": unreadable,
    }


def _winreg_reader():
    import winreg

    def read(path, name):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as k:
                return winreg.QueryValueEx(k, name)[0]
        except OSError:
            return None
    return read


def read_firmware_windows(reg=None):
    """The firmware as the Windows registry shows it to any user. The TPM
    and the boot entries need an administrator (Get-Tpm, bcdedit): null."""
    reg = reg or _winreg_reader()
    b = r"HARDWARE\DESCRIPTION\System\BIOS"

    def s(name):
        v = reg(b, name)
        return str(v).strip() if v is not None else None
    major, minor = reg(b, "BIOSMajorRelease"), reg(b, "BIOSMinorRelease")
    fw = reg(r"SYSTEM\CurrentControlSet\Control", "PEFirmwareType")
    sb = reg(r"SYSTEM\CurrentControlSet\Control\SecureBoot\State",
             "UEFISecureBootEnabled")
    return {
        "source": "windows registry",
        "system": {"vendor": s("SystemManufacturer"),
                   "product": s("SystemProductName"),
                   "version": s("SystemVersion")},
        "board": {"vendor": s("BaseBoardManufacturer"),
                  "name": s("BaseBoardProduct"),
                  "version": s("BaseBoardVersion")},
        "bios": {"vendor": s("BIOSVendor"), "version": s("BIOSVersion"),
                 "date": s("BIOSReleaseDate"),
                 "release": "%s.%s" % (major, minor)
                 if major is not None and minor is not None else None,
                 "ec_release": None},
        "chassis": {"type": None, "vendor": None},
        "firmware_mode": {1: "legacy", 2: "uefi"}.get(fw),
        "secure_boot": None if sb is None else bool(sb),
        "setup_mode": None,
        "tpm": None,
        "boot": None,
        "unreadable": ["tpm (Get-Tpm, as administrator)",
                       "boot entries (bcdedit, as administrator)"],
    }


def read_firmware():
    if os.name == "nt":
        return read_firmware_windows()
    return read_firmware_linux()


def _placeholder(v):
    return v is not None and v.strip().casefold() in PLACEHOLDERS


def _bios_date(text):
    """A date from SMBIOS (MM/DD/YYYY), or None."""
    m = re.match(r"(\d{1,2})/(\d{1,2})/(\d{4})", text or "")
    if not m:
        return None
    try:
        return date(int(m.group(3)), int(m.group(1)), int(m.group(2)))
    except ValueError:
        return None


def virtual_platform(info):
    hay = " ".join(str(x or "") for x in (
        info["system"]["vendor"], info["system"]["product"],
        info["board"]["vendor"], info["bios"]["vendor"],
        info["bios"]["version"])).casefold()
    for needle, name in VIRTUAL:
        if needle in hay:
            return name
    return None


def explain_firmware(info, today=None):
    """What each reading means, and what to look at: a list of
    {topic, value, meaning, advice, level}; level is info, note or warn."""
    today = today or date.today()
    out = []

    def add(topic, value, meaning, advice="", level="info"):
        out.append({"topic": topic, "value": value, "meaning": meaning,
                    "advice": advice, "level": level})
    sysv, board, bios = info["system"], info["board"], info["bios"]
    vm = virtual_platform(info)
    name = " ".join(x for x in (sysv["vendor"], sysv["product"]) if x and
                    not _placeholder(x)) or None
    if vm:
        add("computer", name, "A virtual machine (%s). These readings "
            "describe the virtual firmware the hypervisor presents, not a "
            "physical board." % vm, "Firmware updates and Secure Boot are "
            "set by whoever runs the host, not from inside this machine.",
            "note")
    elif name:
        add("computer", name, "Who built the machine and its model. Firmware "
            "updates come from this maker, for this exact model.")
    bname = " ".join(x for x in (board["vendor"], board["name"]) if x and
                     not _placeholder(x)) or None
    if board["vendor"] or board["name"]:
        add("board", bname, "The motherboard. A BIOS update must be made "
            "for exactly this board; one for a similar board can leave the "
            "machine unable to start.")
    blanks = [k for k, v in (("system vendor", sysv["vendor"]),
                             ("product", sysv["product"]),
                             ("board", board["name"]))
              if _placeholder(v)]
    if blanks:
        add("unset fields", ", ".join(blanks), "The maker left these fields "
            "at a placeholder value. Nothing is wrong with the machine, but "
            "tools that recognise a machine by them (fwupd, vendor "
            "updaters) may not find it.", level="note")
    if bios["version"] or bios["date"]:
        when = _bios_date(bios["date"])
        val = " ".join(x for x in (bios["vendor"], bios["version"],
                                   "(%s)" % bios["date"] if bios["date"]
                                   else None) if x)
        meaning = ("The firmware that starts the machine before the "
                   "operating system: it tests the hardware, sets up memory "
                   "and the processor, and hands over to the boot loader. It "
                   "also carries the processor's microcode at start.")
        if when and not vm:
            years = (today - when).days / 365.25
            if years >= 3:
                add("bios", val, meaning, "Released %.0f years ago. Makers "
                    "publish fixes in later releases (security, processor "
                    "microcode, memory compatibility); see if one exists for "
                    "this board: tawjih hw firmware check, or the maker's "
                    "support page." % years, "note")
            else:
                add("bios", val, meaning + " Released %.1f years ago."
                    % years)
        else:
            add("bios", val, meaning)
    mode = info["firmware_mode"]
    if mode == "uefi":
        add("firmware mode", "UEFI", "The machine started through UEFI, the "
            "current firmware interface. Secure Boot and firmware updates "
            "delivered as UEFI capsules (as fwupd does) need it.")
    elif mode == "legacy":
        add("firmware mode", "legacy BIOS", "The machine started the old "
            "way (BIOS, or UEFI in compatibility mode, CSM). Secure Boot is "
            "not available in this mode, and capsule updates cannot be "
            "applied from the operating system.", "Switching to UEFI means "
            "changing how the disk boots; do it only with a backup and the "
            "maker's instructions.", "note")
    sb = info["secure_boot"]
    if sb is True:
        add("secure boot", "on", "The firmware starts only boot loaders "
            "signed with keys it trusts, which keeps boot-level malware out. "
            "Kernel modules that are not signed (some GPU drivers built "
            "locally) must be signed with an enrolled key (MOK) to load.")
    elif sb is False:
        add("secure boot", "off", "Any boot loader can start, signed or "
            "not.", "If it was not turned off on purpose (for example for "
            "an unsigned driver), it can be turned on in the firmware's "
            "setup screen.", "note")
    elif mode == "uefi":
        add("secure boot", None, "Could not be read here.", level="note")
    if info.get("setup_mode"):
        add("setup mode", "on", "No platform key is enrolled, so Secure Boot "
            "keys can be changed by software. This is normal only while "
            "the machine is being set up.", "Enroll keys, or restore the "
            "factory keys, in the firmware's setup screen.", "warn")
    tpm = info["tpm"]
    if tpm and tpm["present"]:
        add("tpm", tpm["version"] or "present", "A security chip that keeps "
            "keys and measures what starts: used for disk encryption "
            "unlocked at boot (BitLocker, LUKS with systemd-cryptenroll) "
            "and required (2.0) by Windows 11.")
    elif tpm and not tpm["present"]:
        add("tpm", "none", "No TPM is visible to the operating system. It "
            "may be absent, or turned off in the firmware's setup (often "
            "named fTPM, PTT or Security Chip).", level="note")
    ctype = info["chassis"]["type"]
    if ctype:
        add("chassis", CHASSIS.get(ctype, "type %d" % ctype), "The kind of "
            "case the maker declares; laptops and servers often get "
            "different firmware updates and power settings.")
    boot = info["boot"]
    if boot and boot["entries"]:
        cur = boot["current"]
        lines = ["%s%s %s%s" % ("*" if e["id"] == cur else " ", e["id"],
                                e["description"] or "?",
                                "" if e["active"] else " (inactive)")
                 for e in boot["entries"]]
        add("boot order", lines, "The order in which the firmware tries to "
            "start; * marks the entry this system started from. An inactive "
            "entry is skipped.")
    if info["unreadable"]:
        add("not read", info["unreadable"], "These need administrator "
            "rights, or this system does not expose them.", level="note")
    return out


# ------------------------------------------------------------------ sensors
def read_hwmon(hwmon_dir="/sys/class/hwmon"):
    """Temperatures (°C), power (W) and fans (RPM) from Linux hwmon."""
    out = []
    base = Path(hwmon_dir)
    if not base.is_dir():
        return out
    for d in sorted(base.iterdir()):
        chip = _text(d / "name") or d.name
        for f in sorted(d.glob("temp*_input")):
            stem = f.name[:-len("_input")]
            v = _text(f)
            if v is None or not v.lstrip("-").isdigit():
                continue
            crit, high = _text(d / (stem + "_crit")), _text(d / (stem + "_max"))
            out.append({"kind": "temperature", "chip": chip,
                        "label": _text(d / (stem + "_label")) or stem,
                        "value": int(v) / 1000.0, "unit": "C",
                        "high": int(high) / 1000.0 if high and high.lstrip(
                            "-").isdigit() and int(high) > 0 else None,
                        "critical": int(crit) / 1000.0 if crit and
                        crit.lstrip("-").isdigit() and int(crit) > 0
                        else None})
        for f in sorted(d.glob("power*_*")):
            if not f.name.endswith(("_input", "_average")):
                continue
            v = _text(f)
            if v and v.isdigit():
                out.append({"kind": "power", "chip": chip,
                            "label": _text(d / (f.name.split("_")[0] +
                                                "_label")) or f.name,
                            "value": round(int(v) / 1e6, 2), "unit": "W"})
        for f in sorted(d.glob("fan*_input")):
            v = _text(f)
            if v and v.isdigit():
                out.append({"kind": "fan", "chip": chip,
                            "label": _text(d / (f.name[:-6] + "_label")) or
                            f.name[:-6], "value": int(v), "unit": "RPM"})
    return out


def read_rapl(powercap_dir="/sys/class/powercap", seconds=0.5):
    """Package power from Intel RAPL energy counters, two readings apart.
    Recent kernels let only root read them: then []."""
    out = []
    base = Path(powercap_dir)
    zones = sorted(base.glob("intel-rapl:[0-9]")) if base.is_dir() else []
    first = {z: _text(z / "energy_uj") for z in zones}
    first = {z: int(v) for z, v in first.items() if v and v.isdigit()}
    if not first:
        return out
    time.sleep(seconds)
    for z, e0 in first.items():
        e1 = _text(z / "energy_uj")
        if e1 and e1.isdigit() and int(e1) >= e0:
            out.append({"kind": "power", "chip": "rapl",
                        "label": _text(z / "name") or z.name,
                        "value": round((int(e1) - e0) / 1e6 / seconds, 2),
                        "unit": "W"})
    return out


GPU_SENSORS = ("--query-gpu=index,name,temperature.gpu,power.draw,"
               "power.limit,clocks.sm,clocks.max.sm,fan.speed,"
               "utilization.gpu")


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None                 # [N/A], [Not Supported]


def parse_gpu_sensors(text):
    rows = []
    for line in (text or "").strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 9:
            continue
        rows.append({"index": int(p[0]), "vendor": "nvidia", "name": p[1],
                     "temperature": _num(p[2]), "power": _num(p[3]),
                     "power_limit": _num(p[4]), "clock_sm": _num(p[5]),
                     "clock_sm_max": _num(p[6]), "fan": _num(p[7]),
                     "utilization": _num(p[8])})
    return rows


def read_gpu_sensors(smi=None):
    smi = smi or shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        r = subprocess.run([smi, GPU_SENSORS, "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_gpu_sensors(r.stdout) if r.returncode == 0 else None


VENDORS = {"0x10de": "nvidia", "0x1002": "amd", "0x8086": "intel"}
VISIBLE_ENV = {"nvidia": "CUDA_VISIBLE_DEVICES", "amd": "HIP_VISIBLE_DEVICES",
               "intel": "ZE_AFFINITY_MASK"}
PCI_IDS = ("/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids",
           "/usr/share/pci.ids")


def pci_name(vendor, device, files=PCI_IDS):
    """The device's name from pci.ids, when the system has the list."""
    v, d = vendor.lower().replace("0x", ""), device.lower().replace("0x", "")
    for f in files:
        try:
            with open(f, encoding="utf-8", errors="replace") as h:
                inside = False
                for line in h:
                    if not line.startswith("\t"):
                        inside = line[:4].lower() == v
                    elif inside and not line.startswith("\t\t") and \
                            line[1:5].lower() == d:
                        return line[5:].strip()
        except OSError:
            continue
    return None


def _int_file(path):
    v = _text(path)
    return int(v) if v and v.lstrip("-").isdigit() else None


def read_drm_gpus(drm_dir="/sys/class/drm", pci_files=PCI_IDS):
    """AMD and Intel GPUs from the kernel's DRM devices (amdgpu, i915, xe),
    in PCI order; NVIDIA's are left to nvidia-smi. VRAM and use are read
    where the driver shows them (amdgpu does; Intel's often do not)."""
    out = []
    base = Path(drm_dir)
    cards = [c for c in base.glob("card[0-9]*") if re.fullmatch(
        r"card\d+", c.name)] if base.is_dir() else []
    found = []
    for c in cards:
        dev = c / "device"
        vendor = (_text(dev / "vendor") or "").lower()
        kind = VENDORS.get(vendor)
        if kind not in ("amd", "intel"):
            continue
        pci = os.path.basename(os.path.realpath(dev))
        found.append((kind, pci, c, dev, vendor))
    for kind in ("amd", "intel"):
        mine = sorted((f for f in found if f[0] == kind), key=lambda f: f[1])
        for k, (_, pci, c, dev, vendor) in enumerate(mine):
            device = _text(dev / "device") or ""
            total = _int_file(dev / "mem_info_vram_total")
            used = _int_file(dev / "mem_info_vram_used")
            temp = power = None
            for h in sorted((dev / "hwmon").glob("hwmon*")) if (
                    dev / "hwmon").is_dir() else []:
                t_ = _int_file(h / "temp1_input")
                p_ = _int_file(h / "power1_average") or \
                    _int_file(h / "power1_input")
                temp = t_ / 1000.0 if t_ is not None else temp
                power = round(p_ / 1e6, 2) if p_ is not None else power
            numa = _int_file(dev / "numa_node")
            out.append({
                "index": k, "vendor": kind, "card": c.name, "pci": pci,
                "name": pci_name(vendor, device, pci_files) or
                "%s GPU %s" % (kind.upper() if kind == "amd" else "Intel",
                               device),
                "total": total, "used": used,
                "free": total - used if total is not None and used is not None
                else None,
                "busy": _int_file(dev / "gpu_busy_percent"),
                "temperature": temp, "power": power, "power_limit": None,
                "numa_node": numa if numa is not None and numa >= 0 else None,
                "source": "%s sysfs" % ("amdgpu" if kind == "amd" else "drm"),
                "env": VISIBLE_ENV[kind]})
    return out


NVIDIA_QUERY = ("--query-gpu=index,name,memory.total,memory.used,memory.free,"
                "utilization.gpu,temperature.gpu,power.draw,power.limit,"
                "pci.bus_id")


def parse_nvidia(text):
    rows = []
    for line in (text or "").strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 10:
            continue
        mib = 2 ** 20
        tot, used, free = (_num(p[2]), _num(p[3]), _num(p[4]))
        rows.append({"index": int(p[0]), "vendor": "nvidia", "name": p[1],
                     "pci": p[9].lower()[-12:] if p[9] else None,
                     "total": int(tot * mib) if tot is not None else None,
                     "used": int(used * mib) if used is not None else None,
                     "free": int(free * mib) if free is not None else None,
                     "busy": _num(p[5]), "temperature": _num(p[6]),
                     "power": _num(p[7]), "power_limit": _num(p[8]),
                     "numa_node": None, "source": "nvidia-smi",
                     "env": VISIBLE_ENV["nvidia"]})
    return rows


def read_gpus(smi=None, drm_dir="/sys/class/drm", pci_bus="/sys/bus/pci"):
    """Every GPU this machine shows, whatever its maker: NVIDIA through
    nvidia-smi, AMD and Intel through the kernel."""
    gpus = []
    smi = smi or shutil.which("nvidia-smi")
    if smi:
        try:
            r = subprocess.run([smi, NVIDIA_QUERY,
                                "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=5)
            if r.returncode == 0:
                gpus += parse_nvidia(r.stdout)
        except (OSError, subprocess.SubprocessError):
            pass
        for g in gpus:
            if g["pci"]:
                g["numa_node"] = _int_file(Path(pci_bus) / "devices" /
                                           g["pci"] / "numa_node")
                if g["numa_node"] is not None and g["numa_node"] < 0:
                    g["numa_node"] = None
    if os.name != "nt":
        gpus += read_drm_gpus(drm_dir)
    return gpus


def read_sensors():
    notes = []
    sensors = read_hwmon() + read_rapl() if os.name != "nt" else []
    if os.name == "nt":
        notes.append("Windows shows temperatures and power to administrator "
                     "tools only (WMI); GPUs are read through nvidia-smi")
    elif not any(s["kind"] == "temperature" for s in sensors):
        notes.append("no temperature sensors in /sys/class/hwmon (a virtual "
                     "machine, a container, or the sensor drivers are not "
                     "loaded: sensors-detect from lm-sensors finds them)")
    gpus = read_gpu_sensors()
    if gpus is None:
        notes.append("no NVIDIA GPU readings (nvidia-smi is not here or did "
                     "not answer)")
    gpus = list(gpus or [])
    if os.name != "nt":
        for g in read_drm_gpus():
            gpus.append({"index": g["index"], "vendor": g["vendor"],
                         "name": g["name"], "temperature": g["temperature"],
                         "power": g["power"], "power_limit": None,
                         "clock_sm": None, "clock_sm_max": None, "fan": None,
                         "utilization": g["busy"]})
    return {"sensors": sensors, "gpus": gpus, "notes": notes}


def judge_sensors(reading):
    """Warnings: a temperature at or near its limit, a GPU at its power
    limit or hot."""
    out = []
    for s in reading["sensors"]:
        if s["kind"] != "temperature":
            continue
        lim = s.get("critical") or s.get("high")
        if lim and s["value"] >= lim - 5:
            out.append("%s %s: %.0f °C, within 5 °C of its limit (%.0f °C)"
                       % (s["chip"], s["label"], s["value"], lim))
    for g in reading["gpus"]:
        if g["temperature"] is not None and g["temperature"] >= 85:
            out.append("GPU %d: %.0f °C; most GPUs slow themselves down "
                       "from about 85-90 °C" % (g["index"], g["temperature"]))
        if g["power"] and g["power_limit"] and \
                g["power"] >= 0.97 * g["power_limit"]:
            out.append("GPU %d: drawing %.0f W of its %.0f W limit; it may "
                       "be held back by power" % (g["index"], g["power"],
                                                  g["power_limit"]))
    return out


# --------------------------------------------------------------------- VRAM
PRECISION_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1,
                   "int4": 0.5}
RUNTIME_OVERHEAD = 512 * 2 ** 20    # CUDA context and allocator, per GPU
OVERHEAD_SHARE = 0.10               # fragmentation, activations, workspace


def parse_count(text):
    """7B, 70b, 1.5e9, 350M -> a number."""
    m = re.fullmatch(r"\s*([0-9.]+(?:e[0-9]+)?)\s*([kmbt]?)\s*", str(text),
                     re.I)
    if not m:
        raise ValueError("not a parameter count: %s (such as 7B or 350M)"
                         % text)
    return float(m.group(1)) * {"": 1, "k": 1e3, "m": 1e6, "b": 1e9,
                                "t": 1e12}[m.group(2).lower()]


def estimate_vram(params, precision="bf16", layers=None, kv_heads=None,
                  head_dim=None, context=4096, batch=1, kv_precision=None,
                  train=False):
    """Bytes a model needs on GPUs, by part, with the assumptions."""
    if precision not in PRECISION_BYTES:
        raise ValueError("precision is one of " + ", ".join(PRECISION_BYTES))
    kvp = kv_precision or ("bf16" if precision in ("int8", "int4", "fp8")
                           else precision)
    weights = params * PRECISION_BYTES[precision]
    kv = None
    if layers and kv_heads and head_dim:
        kv = 2 * layers * kv_heads * head_dim * PRECISION_BYTES[kvp] * \
            context * batch
    assumptions = ["weights: %s bytes a parameter (%s)"
                   % (PRECISION_BYTES[precision], precision)]
    parts = {"weights": weights}
    if train:
        parts["gradients_and_adam"] = params * 16 - weights \
            if params * 16 > weights else 0
        assumptions.append("training: 16 bytes a parameter in all for "
                           "weights, gradients and Adam's two moments in "
                           "mixed precision; activations are NOT included "
                           "and grow with batch and context")
    if kv is not None:
        parts["kv_cache"] = kv
        assumptions.append("KV cache: 2 x %d layers x %d KV heads x %d head "
                           "size x %s bytes (%s) x %d tokens x batch %d"
                           % (layers, kv_heads, head_dim, PRECISION_BYTES[kvp],
                              kvp, context, batch))
    else:
        assumptions.append("KV cache: not estimated (give the layers, KV "
                           "heads and head size, or an architecture file)")
    sub = sum(parts.values())
    parts["overhead"] = sub * OVERHEAD_SHARE
    assumptions.append("overhead: %d%% for fragmentation, activations and "
                       "workspace, and %d MiB a GPU for the CUDA context"
                       % (OVERHEAD_SHARE * 100, RUNTIME_OVERHEAD // 2 ** 20))
    return {"params": params, "precision": precision, "parts": parts,
            "total": sum(parts.values()), "per_gpu_fixed": RUNTIME_OVERHEAD,
            "assumptions": assumptions}


def fit_gpus(est, gpus):
    """Which GPUs it fits on alone, and how many it needs split evenly
    (tensor parallel), by each GPU's free memory now."""
    total, fixed = est["total"], est["per_gpu_fixed"]
    alone = [g["index"] for g in gpus if g["free"] >= total + fixed]
    need = None
    free = sorted((g["free"] for g in gpus), reverse=True)
    for k in range(1, len(free) + 1):
        if all(f >= total / k + fixed for f in free[:k]):
            need = k
            break
    return {"alone": alone, "split_over": need,
            "largest_free": free[0] if free else None}


def gib(b):
    if b is None:
        return "?"
    if b < 2 ** 30:
        return "%.0f MiB" % (b / 2 ** 20)
    return "%.1f GiB" % (b / 2 ** 30)


__all__ = [
    "CHASSIS", "DMI_FIELDS", "EFI_GLOBAL", "PRECISION_BYTES",
    "estimate_vram", "gib", "explain_firmware", "fit_gpus", "judge_sensors",
    "parse_count", "parse_gpu_sensors", "parse_load_option",
    "NVIDIA_QUERY", "VENDORS", "VISIBLE_ENV", "parse_nvidia", "pci_name",
    "read_drm_gpus", "read_gpus",
    "read_firmware", "read_firmware_linux", "read_firmware_windows",
    "read_gpu_sensors", "read_hwmon", "read_rapl", "read_sensors",
    "virtual_platform",
]
