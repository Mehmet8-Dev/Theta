import argparse
import unittest
from contextlib import ExitStack
from threading import Event
from types import SimpleNamespace

from theta_model import configure
from theta_model.groups import Router, partition


def options(*args):
    parser = argparse.ArgumentParser()
    configure(parser.add_subparsers())
    return parser.parse_args(["model", *args[:1], "fixture.gguf", *args[1:]])


class Replica:
    def __init__(self):
        self.tokens = SimpleNamespace(encode=lambda text: [1])
        self.spec = {"context": 32}
        self.profiles = [{"budget": 1024}]
        self.ready = [{"ready": "cpu"}]
        self.epoch = 0
        self.valid = True
        self.jobs = []
        self.started = Event()
        self.resume = Event()
        self.released = Event()
        self.stack = ExitStack()
        self.stack.callback(self.released.set)

    def generate(self, text, count):
        self.epoch += 1
        self.started.set()
        if not self.resume.wait(3):
            raise TimeoutError()
        return dict(text=text, batch=[])


class Groups(unittest.TestCase):
    def test_defaults_and_partition(self):
        for op in ("run", "serve"):
            args = options(op)
            self.assertEqual((args.groups, args.thermal), (1, "off"))
        args = options("serve", "--groups", "2", "--ranks", "2", "--android", "a",
                       "--android", "b", "--memory", "16,32,48,64",
                       "--backends", "cpu,vulkan:0,vulkan:0,cpu")
        a, b = partition(args)
        self.assertNotEqual(a.group_id, b.group_id)
        self.assertEqual((a.android, a.memory, a.backends), (["a"], "16,48", "cpu,vulkan:0"))
        self.assertEqual((b.android, b.memory, b.backends), (["b"], "32,64", "vulkan:0,cpu"))

    def test_phone_coordinator_and_invalid_assignments(self):
        args = options("run", "--groups", "2", "--android", "a")
        pc, phone = partition(args)
        self.assertFalse(pc.android_only)
        self.assertTrue(phone.android_only)
        for extra in ([], ["--android", "a", "--apk"], ["--android", "a", "--android", "a"]):
            with self.assertRaises(ValueError):
                partition(options("run", "--groups", "2", *extra))

    def test_cancel_only_one_active_group_and_its_queue(self):
        a, b = Replica(), Replica()
        router = Router([a, b])
        try:
            jobs = [router.enqueue(str(i), 1) for i in range(4)]
            self.assertEqual([i for i, _ in jobs], [0, 1, 0, 1])
            self.assertTrue(a.started.wait(2) and b.started.wait(2))
            router.cancel(0)
            for i in (0, 2):
                with self.assertRaises(RuntimeError):
                    jobs[i][1].result(timeout=1)
            a.resume.set()
            self.assertTrue(a.released.wait(2))
            self.assertFalse(b.released.is_set())
            b.resume.set()
            for i in (1, 3):
                self.assertEqual(jobs[i][1].result(timeout=2)["text"], str(i))
            self.assertEqual(router.submit("next", 1)["group"], 1)
            self.assertEqual([s["epoch"] for s in router.status()], [1, 3])
            router.cancel(1)
            with self.assertRaises(RuntimeError):
                router.enqueue("closed", 1)
        finally:
            a.resume.set()
            b.resume.set()
            router.close()
