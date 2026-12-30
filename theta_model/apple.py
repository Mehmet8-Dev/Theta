"""Read-only inventory for Apple stage placement and Thunderbolt validation."""
import ipaddress
import json
import os
import platform
import re
import shutil
import subprocess


def _run(*argv):
    program = shutil.which(argv[0])
    if not program:
        return None
    try:
        return subprocess.check_output(
            [program, *argv[1:]], text=True, stderr=subprocess.DEVNULL, timeout=8,
            env={**os.environ, "LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _fields(text):
    return dict(
        (key.strip(), value.strip())
        for line in (text or "").splitlines()
        for key, delim, value in [line.partition(":")]
        if delim
    )


def _rdma_ports(raw):
    device = None
    ports = []
    for line in (raw or "").splitlines():
        key, _, value = line.strip().partition(":")
        if key == "hca_id":
            device = re.fullmatch(r"rdma_(en\d+)", value.strip())
        elif key == "state" and device:
            state = value.strip().split()
            ports.append(dict(name=device[0], interface=device[1],
                              active=bool(state and state[0] == "PORT_ACTIVE")))
    return ports


def capabilities(peer=None):
    peer = str(ipaddress.IPv4Address(peer)) if peer else None
    supported = platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64")
    report = dict(apple_silicon=supported, macos=platform.mac_ver()[0],
                  metal=[], ane="unverified", rdma_ports=[], route=None)
    if not supported:
        report["reason"] = "requires_apple_silicon_macos"
        return report
    raw = _run("system_profiler", "SPHardwareDataType", "SPDisplaysDataType", "-json")
    if raw:
        try:
            data = json.loads(raw)
        except ValueError:
            data = {}
        hardware = next(iter(data.get("SPHardwareDataType", [])), {})
        report["model"] = hardware.get("machine_model")
        report["chip"] = hardware.get("chip_type")
        report["metal"] = [
            dict(name=display.get("sppci_model"), support=display.get("spdisplays_metal"))
            for display in data.get("SPDisplaysDataType", [])
            if display.get("spdisplays_metal")
        ]
    memory = _run("sysctl", "-n", "hw.memsize")
    report["unified_memory_bytes"] = int(memory) if memory and memory.strip().isdigit() else None
    report["sdk"] = (_run("xcrun", "--sdk", "macosx", "--show-sdk-version") or "").strip() or None
    report["rdma_ports"] = _rdma_ports(_run("ibv_devinfo"))
    version = tuple(int(n) for n in report["macos"].split(".")[:2] if n.isdigit())
    report["rdma_os_supported"] = version >= (26, 2)
    if peer:
        route = _fields(_run("route", "-n", "get", peer))
        interface = route.get("interface")
        ports = _run("networksetup", "-listallhardwareports") or ""
        thunderbolt = {
            fields["Device"] for block in ports.split("\n\n")
            if (fields := _fields(block)).get("Hardware Port", "").startswith("Thunderbolt")
            and "Device" in fields
        }
        report["route"] = dict(
            peer=peer, interface=interface, gateway=route.get("gateway"),
            thunderbolt_ip=interface in thunderbolt,
            active_rdma_interface=any(p["interface"] == interface and p["active"]
                                      for p in report["rdma_ports"]),
        )
    return report
