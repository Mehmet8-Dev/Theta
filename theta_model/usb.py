"""Read-only discovery of a directly connected Android USB tether."""
import ipaddress
import json
import re
import subprocess
from pathlib import Path

from .gguf import check


def usb_route(serial):
    adb = ["adb", "-s", serial, "shell", "ip", "-4"]

    def read(cmd):
        return subprocess.check_output(cmd, text=True, timeout=8)

    addresses = read(adb + ["-o", "addr", "show", "up"])
    peers = re.findall(r"^\d+: ((?:rndis|usb|ncm)\d+)(?:@\S+)?\s+inet ([\d./]+)", addresses, re.M)
    check(peers, "No active Android USB tether. Refusing Wi-Fi fallback")
    pairs = []
    for card in json.loads(read(["ip", "-j", "-4", "addr", "show", "up"])):
        dev = card["ifname"]
        driver = Path("/sys/class/net", dev, "device/driver").resolve().name
        if driver not in ("rndis_host", "cdc_ncm", "cdc_ether"):
            continue
        for iface, cidr in peers:
            phone = ipaddress.IPv4Interface(cidr)
            for addr in card.get("addr_info", []):
                host = ipaddress.IPv4Interface(f"{addr['local']}/{addr['prefixlen']}")
                if host.ip != phone.ip and host.ip in phone.network and phone.ip in host.network:
                    pairs.append((dev, iface, str(host.ip), str(phone.ip)))
    check(len(pairs) == 1, "Expected one matching Linux USB tether address")
    dev, iface, host, phone = pairs[0]
    routes = json.loads(read(["ip", "-j", "-4", "route", "get", phone]))
    check(
        len(routes) == 1 and routes[0].get("dev") == dev
        and routes[0].get("prefsrc") == host and "gateway" not in routes[0],
        "PC route does not use the USB tether",
    )
    reverse = read(adb + ["route", "get", host]).split()
    fields = set(zip(reverse, reverse[1:]))
    check(
        "via" not in reverse and ("dev", iface) in fields
        and ("src", phone) in fields,
        "Android route does not use the USB tether",
    )
    return host, phone
