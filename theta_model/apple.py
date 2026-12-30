"""Read-only inventory for Apple stage placement and Thunderbolt validation."""
import ipaddress
import json
import os
import platform
import re
import shutil
import subprocess

from .gguf import check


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


def tcp_route(peer, run):
    route = _fields(run("route", "-n", "get", peer))
    interface = route.get("interface")
    hardware = {}
    for block in (run("networksetup", "-listallhardwareports") or "").split("\n\n"):
        fields = _fields(block)
        if "Device" in fields:
            hardware[fields["Device"]] = fields.get("Hardware Port", "")
    label = hardware.get(interface, "")
    members = []
    if interface and re.fullmatch(r"bridge\d+", interface):
        members = re.findall(r"^\s*member:\s+(\S+)", run("ifconfig", interface) or "", re.MULTILINE)
        if members and all(hardware.get(member, "").startswith("Thunderbolt") for member in members):
            label = "Thunderbolt Bridge"
        elif members and any(hardware.get(member, "").startswith("Thunderbolt") for member in members):
            label = "Mixed bridge"
        elif members:
            label = hardware.get(members[0], "") if len(members) == 1 else "Bridge"
    if label.startswith("Thunderbolt"):
        kind = "thunderbolt_ip"
    elif "Ethernet" in label:
        kind = "ethernet"
    elif label == "Wi-Fi":
        kind = "wifi"
    elif label == "Mixed bridge":
        kind = "mixed_bridge"
    else:
        kind = "other" if interface else "unreachable"
    return dict(peer=peer, interface=interface, hardware_port=label or None, bridge_members=members,
                gateway=route.get("gateway"), kind=kind,
                thunderbolt_ip=kind == "thunderbolt_ip")


def rdma_status(port, run):
    version = (run("sw_vers", "-productVersion") or "").strip()
    parts = re.match(r"(\d+)\.(\d+)", version)
    if not parts or tuple(map(int, parts.groups())) < (26, 2):
        return "macos_26_2_required"
    raw = run("ibv_devinfo")
    if raw is None:
        return "verbs_inventory_unavailable"
    selected = [entry for entry in _rdma_ports(raw) if entry["name"] == port]
    if not selected:
        return "port_missing"
    if not any(entry["active"] for entry in selected):
        return "port_inactive"
    return "port_active"


def cable_edges(entries, ranks, *, ring):
    """Return the exact cables required by the selected collective route."""
    expected = {(0, rank) for rank in range(1, ranks)}
    if ring:
        expected = {(rank, rank + 1) for rank in range(ranks - 1)} | {(0, ranks - 1)}
    edges = {}
    occupied = set()
    for entry in entries:
        match = re.fullmatch(r"([0-3]):(rdma_en\d+),([0-3]):(rdma_en\d+)", entry)
        check(match is not None, "Expected an RDMA cable like 0:rdma_en2,1:rdma_en3")
        left, left_port, right, right_port = match.groups()
        ends = tuple(sorted(((int(left), left_port), (int(right), right_port))))
        pair = tuple(rank for rank, _ in ends)
        check(pair in expected and pair not in edges and not occupied.intersection(ends),
              f"Unused or duplicate RDMA cable or port: {entry}")
        edges[pair] = ends
        occupied.update(ends)
    missing = sorted(expected - edges.keys())
    check(not missing, f"Missing direct Thunderbolt edges: {missing}")
    return [edges[pair] for pair in sorted(edges)]


def capabilities(peer=None, *, rdma_port=None, helper=None):
    peer = str(ipaddress.IPv4Address(peer)) if peer else None
    supported = platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64")
    report = dict(apple_silicon=supported, macos=platform.mac_ver()[0],
                  metal=[], ane="unverified", core_ml_devices=None, rdma_ports=[], route=None)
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
    if helper:
        raw = _run(str(helper), "--inventory")
        if raw:
            try:
                report["native"] = json.loads(raw)
                report["core_ml_devices"] = report["native"]["core_ml_devices"]
            except (ValueError, KeyError, TypeError):
                report["native"] = None
        else:
            report["native"] = None
    if rdma_port:
        report["rdma_request"] = dict(port=rdma_port, reason=rdma_status(rdma_port, _run))
    if peer:
        report["route"] = tcp_route(peer, _run)
        report["route"]["active_rdma_interface"] = any(
            p["interface"] == report["route"]["interface"] and p["active"]
            for p in report["rdma_ports"]
        )
    return report
