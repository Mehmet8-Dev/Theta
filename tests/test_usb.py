import json
import unittest
from pathlib import Path
from unittest.mock import patch

from theta_model.usb import usb_route


class UsbRoute(unittest.TestCase):
    def test_requires_usb_in_both_directions(self):
        host, phone = "192.0.2.2", "192.0.2.1"
        outputs = [
            f"6: rndis0    inet {phone}/24 scope global",
            json.dumps([dict(ifname="enx0", addr_info=[dict(local=host, prefixlen=24)])]),
            json.dumps([dict(dev="enx0", prefsrc=host)]),
            f"{host} dev rndis0 src {phone}",
        ]
        with patch("theta_model.usb.Path.resolve", return_value=Path("rndis_host")):
            with patch("theta_model.usb.subprocess.check_output", side_effect=outputs):
                self.assertEqual(usb_route("test"), (host, phone))
            for index, bad in [
                (0, "3: wlan0 inet 192.0.2.1/24"),
                (1, "[]"),
                (2, json.dumps([dict(dev="wlan0", prefsrc=host)])),
                (3, f"{host} dev wlan0 src {phone}"),
            ]:
                replies = outputs.copy()
                replies[index] = bad
                with self.subTest(index=index), patch(
                    "theta_model.usb.subprocess.check_output", side_effect=replies
                ), self.assertRaises(ValueError):
                    usb_route("test")
