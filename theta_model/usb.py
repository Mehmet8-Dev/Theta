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


def phone_pair(serials):
    """Resolve the two Android USB interfaces without relying on a PC route."""
    check(len(serials) == 2, "Direct Android tethering requires two devices")

    def shell(serial, *args):
        return subprocess.check_output(
            ["adb", "-s", serial, "shell", "ip", "-4", *args], text=True, timeout=8
        )

    endpoints = []
    for serial in serials:
        raw = shell(serial, "-o", "addr", "show", "up")
        candidates = re.findall(
            r"^\d+: ((?:rndis|usb|ncm|eth)\d+)(?:@\S+)?\s+inet ([\d./]+)", raw, re.M
        )
        valid = []
        for iface, cidr in candidates:
            if iface.startswith("eth"):
                driver = subprocess.check_output(
                    ["adb", "-s", serial, "shell", "readlink", "-f",
                     f"/sys/class/net/{iface}/device/driver"], text=True, timeout=8
                ).strip()
                if driver.rsplit("/", 1)[-1] not in ("rndis_host", "cdc_ncm", "cdc_ether"):
                    continue
            valid.append((iface, ipaddress.IPv4Interface(cidr)))
        check(len(valid) == 1, "Expected one unambiguous Android USB interface")
        endpoints.append(valid[0])
    for i, (iface, addr) in enumerate(endpoints):
        other = endpoints[1-i][1].ip
        check(other != addr.ip and other in addr.network, "Android USB subnet mismatch")
        route = shell(serials[i], "route", "get", str(other)).split()
        fields = set(zip(route, route[1:]))
        check("via" not in route and ("dev", iface) in fields and ("src", str(addr.ip)) in fields,
              "Android peer route leaves USB")
    return tuple(str(address.ip) for _, address in endpoints)


def usb_graph(serials, mobile_only=False):
    check(serials and len(set(serials)) == len(serials), "USB requires unique Android devices")
    if mobile_only:
        pair = phone_pair(serials)
        return {serials[1]: pair}
    paths = {serial: usb_route(serial) for serial in serials}
    addresses = [ip for pair in paths.values() for ip in pair]
    check(len(set(addresses)) == len(addresses), "Ambiguous USB endpoint addresses")
    return paths


class TetherRelay:
    """Forward one pinned TLS pair across two verified Linux tether interfaces.

    No keys, application messages or weights are needed here. The listener
    accepts exactly two sockets from the selected phone. Each direction has
    a bounded kernel pipe. Closing the owning group unblocks all four pumps.
    """
    def __init__(self, incoming, outgoing, port):
        import socket
        import threading
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.sockets = []
        self.threads = []
        self.error = None
        self.incoming, self.outgoing, self.port = incoming, outgoing, port
        self.listener = socket.socket()
        try:
            self.listener.settimeout(0.25)
            self.listener.bind((incoming[0], port))
            self.listener.listen(2)
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()
        except BaseException:
            self.listener.close()
            raise

    def shutdown(self):
        import socket
        self.stop.set()
        self.listener.close()
        with self.lock:
            for sock in self.sockets:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def close(self):
        self.shutdown()
        self.thread.join()
        for thread in self.threads:
            thread.join()
        for sock in self.sockets:
            sock.close()

    def pump(self, source, target):
        import os
        import socket
        r, w = os.pipe()
        try:
            while not self.stop.is_set():
                remaining = os.splice(source.fileno(), w, 65536)
                if not remaining:
                    target.shutdown(socket.SHUT_WR)
                    return
                while remaining:
                    n = os.splice(r, target.fileno(), remaining)
                    if not n:
                        raise ConnectionError("Stalled USB relay")
                    remaining -= n
        except OSError as error:
            if not self.stop.is_set():
                self.error = error
                self.shutdown()
        finally:
            os.close(r)
            os.close(w)

    def run(self):
        import socket
        import threading
        import time
        deadline = time.monotonic() + 120
        try:
            for _ in range(2):
                while not self.stop.is_set() and time.monotonic() < deadline:
                    try:
                        src, address = self.listener.accept()
                    except TimeoutError:
                        continue
                    if address[0] == self.incoming[1]:
                        break
                    src.close()
                else:
                    raise TimeoutError("Missing USB relay peer")
                with self.lock:
                    self.sockets.append(src)
                while not self.stop.is_set() and time.monotonic() < deadline:
                    try:
                        dst = socket.create_connection((self.outgoing[1],self.port),
                                                       timeout=1,source_address=(self.outgoing[0],0))
                        break
                    except (ConnectionRefusedError, TimeoutError):
                        self.stop.wait(0.05)
                else:
                    raise TimeoutError("Missing USB hub")
                with self.lock:
                    self.sockets.append(dst)
                    if self.stop.is_set():
                        return
                    for sock in (src,dst):
                        sock.setblocking(True)
                        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    for pair in ((src,dst),(dst,src)):
                        thread = threading.Thread(target=self.pump,args=pair,daemon=True)
                        thread.start()
                        self.threads.append(thread)
        except OSError as error:
            if not self.stop.is_set():
                self.error = error
                self.shutdown()
        finally:
            self.listener.close()
