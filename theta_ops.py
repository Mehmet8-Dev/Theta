"""User-local installation, systemd units and local Compose lifecycle."""
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import secrets
import shutil
import socket
import subprocess as sp
import sys
import tarfile
import tempfile
from datetime import datetime, timezone

HOME = Path.home()
BASE = HOME / ".local/share/theta-c2"
ENTRY = HOME / ".local/bin/theta"
UNITS = HOME / ".config/systemd/user"
FILES = ("ca.pem", "worker.pem", "operator", "postgres-password", "server-ip")
REQUIRED = ("theta", "theta_ops.py", "VERSION", "bin/c2-server", "bin/worker-daemon",
            "bin/infer-cli", "infrastructure/docker/compose.yaml", "apps/dashboard/dist/index.html")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def run(*cmd, **kw):
    return sp.run(cmd, check=True, **kw)


def atomic(path, data, mode=0o600):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        os.fchmod(f.fileno(), mode)
        os.fsync(f.fileno())
    os.replace(f.name, path)


def link(path, target):
    tmp = path.with_name("." + secrets.token_hex(8))
    tmp.symlink_to(target)
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def available(*cmd):
    try:
        return sp.run(cmd, stdout=sp.DEVNULL, stderr=sp.DEVNULL, timeout=8).returncode == 0
    except (OSError, sp.TimeoutExpired):
        return False


def doctor(t, args):
    failures = []

    def report(label, good, optional=False):
        print("OK " if good else "—  " if optional else "ERR", label)
        if not good and not optional:
            failures.append(label)

    report("Linux x86_64", platform.system() == "Linux" and platform.machine() == "x86_64")
    report("Python 3.10+", sys.version_info >= (3, 10))
    for lib in ("libssl.so.3", "libcrypto.so.3", "libstdc++.so.6"):
        try:
            ctypes.CDLL(lib)
            report(lib, True)
        except OSError:
            report(lib, False)
    if not os.getenv("DATABASE_URL"):
        report("Docker Compose", available("docker", "compose", "version"))
        report("Docker bağlantısı", available("docker", "info"))
    for name in ("ssh", "adb", "systemctl", "loginctl"):
        report(name + " (isteğe bağlı)", shutil.which(name), True)
    if t.KIT:
        for name in REQUIRED:
            report(name, (t.ROOT / name).is_file())
        for binary in [t.CLI, t.C2, t.WORKER]:
            report(binary.name + " çalıştırılabilir", os.access(binary, os.X_OK))
    else:
        for name in ("cargo", "cmake", "npm", "node", "git", "cc", "c++", "pkg-config", "strip"):
            report(name, shutil.which(name))
        report("GGML", (t.ROOT / "third_party/ggml/CMakeLists.txt").is_file())
    if t.WORKER.is_file():
        choice = args.backend or os.getenv("THETA_BACKEND", "auto")
        try:
            probe = sp.run([t.WORKER, "--probe", choice], capture_output=True, text=True, timeout=30)
            report("Worker · " + (probe.stdout.strip() if probe.returncode == 0 else choice + " kullanılamıyor"), probe.returncode == 0)
        except (OSError, sp.TimeoutExpired) as exc:
            report(f"Worker ({exc})", False)
    try:
        ip = t.selected_ip(args.ip)
        with socket.socket() as sock:
            sock.bind((ip, 0))
        report("Yerel adres " + ip, True)
    except (OSError, ValueError, RuntimeError, sp.SubprocessError) as exc:
        report(f"LAN adresi ({exc})", False)
        ip = None
    active = (t.DATA / "control.sock").is_socket() and available(str(t.ROOT / "theta"), "nodes")
    if active:
        report("C2 kontrol kanalı", True)
    if ip:
        ports = [(ip, 18443, socket.SOCK_STREAM), (ip, 19444, socket.SOCK_DGRAM)]
        if not active:
            ports += [(ip, 18444, socket.SOCK_STREAM)]
            ports += [("127.0.0.1", int(os.getenv(key, default)), socket.SOCK_STREAM)
                      for key, default in (("C2_PORT", 18080), ("C2_WEB_PORT", 18081))]
        for host, port, kind in ports:
            try:
                with socket.socket(type=kind) as sock:
                    # Match Rust TCP listeners after a recent close (TIME_WAIT).
                    if kind == socket.SOCK_STREAM:
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sock.bind((host, port))
                free = True
            except OSError:
                free = False
            report(f"{host}:{port} {'UDP' if kind == socket.SOCK_DGRAM else 'TCP'} boş", free, active)
    for name in FILES[:-1]:
        path = t.DATA / name
        if path.exists():
            report(name + " izinleri", not path.is_symlink() and not path.stat().st_mode & 0o077)
    if failures:
        raise SystemExit(1)


def backend(value):
    if not re.fullmatch(r"cpu|auto|(?:cuda|vulkan)(?::[0-9]{1,5})?", value):
        raise ValueError("auto, cpu, cuda:N veya vulkan:N seçin.")
    if ":" in value and int(value.split(":")[1]) > 65535:
        raise ValueError("Geçersiz GPU numarası.")
    return value


def backend_option(parser):
    parser.add_argument("--backend", type=backend, help="auto, cpu, cuda:0 veya vulkan:0")


def unit(executable, args, description, selection="auto"):
    return f"""[Unit]
Description=Theta {description}
After=network-online.target
StartLimitIntervalSec=0
[Service]
Type=simple
Environment=THETA_BACKEND={backend(selection)}
ExecStart={executable} {args}
UMask=0077
Restart=on-failure
RestartSec=15
TimeoutStartSec=150
[Install]
WantedBy=default.target
"""


def enable(name, body, linger=False):
    UNITS.mkdir(parents=True, exist_ok=True)
    if linger:
        run("loginctl", "enable-linger", str(os.getuid()))
    atomic(UNITS / name, body.encode())
    run("systemctl", "--user", "daemon-reload")
    run("systemctl", "--user", "enable", "--now", name)


def service(args):
    require(ENTRY.is_file(), "Önce ./theta install çalıştırın.")
    if args.action == "disable":
        run("systemctl", "--user", "disable", "--now", "theta.service")
    elif args.action == "status":
        run("systemctl", "--user", "status", "--no-pager", "theta.service")
    else:
        enable("theta.service", unit("%h/.local/bin/theta", "up", "C2 ve worker", getattr(args,"backend",None) or "auto"), True)


def unpack(archive, dest, names=None):
    seen = set()
    total = 0
    with tarfile.open(archive, "r:gz") as tar:
        for item in tar:
            path = Path(item.name)
            require(not path.is_absolute() and ".." not in path.parts, "Geçersiz arşiv yolu")
            if item.isdir():
                continue
            total += item.size
            require(item.isfile() and item.name not in seen and total <= 4 * 1024**3,
                    "Geçersiz arşiv girdisi")
            seen.add(item.name)
            require(item.name in names if names else item.name.startswith("theta/"), "Beklenmeyen dosya")
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output:
                shutil.copyfileobj(tar.extractfile(item), output)
            target.chmod(0o700 if item.mode & 0o111 else 0o600)
    if names:
        require(seen == set(names), "Eksik yedek")


def deploy(t, args):
    first = args.command == "install"
    require(platform.system() == "Linux" and platform.machine() == "x86_64", "Linux x86-64 gerekli.")
    require(sys.version_info >= (3, 10), "Python 3.10+ gerekli.")
    if not first:
        require(not (args.rollback and args.archive), "--rollback ile paket verilemez.")
        require(bool(args.archive) == bool(args.sha256), "Paket ve --sha256 birlikte kullanılmalı.")
    current = BASE / "current"
    previous = BASE / "previous"
    require(not ENTRY.exists() or (ENTRY.is_symlink() and ENTRY.readlink() == current / "theta"),
            f"{ENTRY} başka bir uygulamaya ait.")
    require(first or current.is_symlink(), "Önce ./theta install çalıştırın.")
    require(not first or not current.exists(), "Kurulum mevcut. theta update kullanın.")
    BASE.mkdir(parents=True, exist_ok=True)
    ENTRY.parent.mkdir(parents=True, exist_ok=True)
    data = BASE / "var"
    if first and any((t.DATA / f).exists() for f in FILES):
        require(not data.exists() or data.resolve() == t.DATA, "İki farklı veri dizini mevcut.")
        if not data.exists():
            data.symlink_to(t.DATA)
        print("Mevcut veri dizini korunuyor:", t.DATA)
    data.mkdir(exist_ok=True)
    ip = t.address(args.ip) if first and args.ip else None
    if getattr(args, "rollback", False):
        require(previous.is_dir(), "Önceki sürüm yok.")
        release = previous.resolve()
    else:
        with tempfile.TemporaryDirectory(dir=BASE) as tmp:
            stage = Path(tmp)
            if first and t.KIT:
                for name in (*REQUIRED[:3], "bin", "benchmarks", "apps/dashboard/dist", "infrastructure/docker",
                             "Theta.apk", "README.md", "LICENSE"):
                    src, dst = t.ROOT / name, stage / "theta" / name
                    dst.parent.mkdir(exist_ok=True, parents=True)
                    if src.is_dir():
                        shutil.copytree(src, dst)
                    elif src.is_file():
                        shutil.copy2(src, dst)
            elif not first and args.archive:
                archive = stage / "kit.tar.gz"
                shutil.copyfile(args.archive, archive)
                require(args.sha256 and digest(archive) == args.sha256.lower(), "SHA-256 doğrulanamadı.")
                unpack(archive, stage)
            else:
                source = t.ROOT
                if not first:
                    source = stage / "src"
                    run("git", "clone", "--depth=1", "--recurse-submodules", "--shallow-submodules",
                        "https://github.com/Mehmet8-Dev/Theta.git", source)
                run("npm", "--prefix", "apps/dashboard", "ci", cwd=source)
                archive = stage / "kit.tar.gz"
                # CMake caches absolute source paths. A fresh checkout cannot reuse
                # the caller's Cargo target directory from an unrelated workspace.
                build_env = os.environ.copy()
                if not first:
                    build_env["CARGO_TARGET_DIR"] = str(stage / "target")
                run(source / "scripts/quick-kit.sh", archive, cwd=source, env=build_env)
                unpack(archive, stage)
            kit = stage / "theta"
            require(all((kit / f).is_file() for f in REQUIRED), "Eksik kurulum paketi.")
            require(not (kit / "var").exists(), "Paket veri dizini içeriyor.")
            version = (kit / "VERSION").read_text().strip()
            require(re.fullmatch("[0-9a-f]{7,40}", version), "Geçersiz sürüm.")
            if (t.ROOT / "bin/android/c5").is_file() and not (kit / "bin/android/c5").is_file():
                print("Bu sürüm Android model çalıştırıcısı içermiyor. Android rank için tam GPU paketini kurun.")
            if not (kit / "Theta.apk").exists() and t.APK.is_file():
                shutil.copy2(t.APK, kit / "Theta.apk")
                print("Mevcut Android APK korundu.")
            run(kit / "theta", "--help", stdout=sp.DEVNULL)
            for name in ["infer-cli", "worker-daemon", "c2-server"]:
                require(os.access(kit / "bin" / name, os.X_OK), "Çalıştırma izni eksik.")
            release = BASE / (version + "-" + secrets.token_hex(3))
            kit.rename(release)
    if ip:
        atomic(data / "server-ip", (ip + "\n").encode())
    old = current.resolve() if current.exists() else None
    running = old and available("systemctl", "--user", "is-active", "--quiet", "theta.service")
    if old:
        link(previous, old)
    link(current, release)
    if first:
        link(ENTRY, current / "theta")
    print(f"Kurulum: {ENTRY} · {release.name}")
    if running:
        try:
            run("systemctl", "--user", "restart", "theta.service")
        except sp.CalledProcessError:
            link(current, old)
            run("systemctl", "--user", "restart", "theta.service")
            raise
    elif first and args.autostart:
        enable("theta.service", unit("%h/.local/bin/theta", "up", "C2 ve worker", getattr(args,"backend",None) or "auto"), True)
    else:
        print("Başlatmak için ~/.local/bin/theta up çalıştırın.")


def configure(commands):
    doctor_parser = commands.add_parser("doctor", help="Yerel bağımlılık, izin ve port kontrolü")
    doctor_parser.add_argument("ip", nargs="?")
    backend_option(doctor_parser)
    install = commands.add_parser("install", help="Kullanıcı hesabına kur")
    backend_option(install)
    install.add_argument("--ip")
    install.add_argument("--autostart", action="store_true")
    update = commands.add_parser("update", help="GitHub main veya doğrulanmış paket ile güncelle")
    update.add_argument("archive", type=Path, nargs="?")
    update.add_argument("--sha256")
    update.add_argument("--rollback", action="store_true")
    service_parser = commands.add_parser("service", help="systemd kullanıcı servisi")
    backend_option(service_parser)
    service_parser.add_argument(
        "action", choices=["enable", "disable", "status"])
    commands.add_parser("backup", help="Yerel PostgreSQL ve kimlikleri yedekle").add_argument(
        "action", choices=["now", "enable", "disable"], nargs="?", default="now")
    restore = commands.add_parser("restore", help="Güvenilir yerel yedeği geri yükle")
    restore.add_argument("archive", type=Path)
    restore.add_argument("--apply", action="store_true")


def postgres(t, *cmd, **kw):
    require(not os.getenv("DATABASE_URL"), "Yedekleme yalnızca yerel Compose kurulumu içindir.")
    env = {**t.public_env(), "POSTGRES_PASSWORD": t.secret("postgres-password", False)}
    return run(*t.COMPOSE, "exec", "-T", "postgres", *cmd, env=env, **kw)


def query(t, sql, db="infer"):
    return postgres(t, "psql", "-X", "-v", "ON_ERROR_STOP=1", "-U", "infer", "-d", db,
                    "-Atc", sql, stdout=sp.PIPE).stdout.decode().strip()


def backup(t):
    folder = t.DATA / "backups"
    folder.mkdir(mode=0o700, exist_ok=True)
    name = datetime.now(timezone.utc).strftime("theta-%Y%m%dT%H%M%SZ-") + secrets.token_hex(3) + ".tar.gz"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        for file in FILES:
            src = t.DATA / file
            require(src.is_file() and not src.is_symlink(), f"Yedek kaynağı eksik: {file}")
            shutil.copyfile(src, stage / file)
        with (stage / "db.dump").open("wb") as dump:
            postgres(t, "pg_dump", "-U", "infer", "-Fc", "--no-owner", "infer", stdout=dump)
        files = [*FILES, "db.dump"]
        hashes = {f: digest(stage / f) for f in files}
        (stage / "manifest.json").write_text(json.dumps(hashes))
        with tarfile.open(stage / name, "w:gz") as archive:
            for file in files + ["manifest.json"]:
                archive.add(stage / file, arcname=file)
        (stage / name).replace(folder / name)
    print("Yedek:", folder / name)
    return folder / name


def restore(t, args):
    files = [*FILES, "db.dump"]
    with tempfile.TemporaryDirectory(dir=t.DATA) as tmp:
        stage = Path(tmp)
        unpack(args.archive, stage, [*files, "manifest.json"])
        require(json.loads((stage / "manifest.json").read_text()) ==
                {f: digest(stage / f) for f in files}, "Yedek özeti uyuşmuyor.")
        t.address((stage / "server-ip").read_text().strip())
        require((stage / "postgres-password").read_bytes() == (t.DATA / "postgres-password").read_bytes(),
                "Yedek başka bir PostgreSQL kurulumu için.")
        require((stage / "ca.pem").read_bytes() == (t.DATA / "ca.pem").read_bytes(),
                "Yedek başka bir kümeye ait.")
        with (stage / "db.dump").open("rb") as dump:
            postgres(t, "pg_restore", "--list", stdin=dump, stdout=sp.DEVNULL)
        if not args.apply:
            print("Arşiv ve küme kontrolü geçti. Uygulamak için C2’yi durdurup --apply ekleyin.")
            return
        require(not available(t.ROOT / "theta", "nodes"), "Önce C2’yi durdurun.")
        require(query(t, "SELECT count(*) FROM pg_stat_activity WHERE datname=current_database() "
                      "AND pid<>pg_backend_pid()") == "0", "Veritabanı kullanılıyor.")
        epoch = int(query(t, "SELECT epoch FROM cluster_state WHERE singleton"))
        safety = backup(t)
        changed = ["operator", "worker.pem", "server-ip"]
        previous = {f: (t.DATA / f).read_bytes() for f in changed}
        try:
            for f in changed:
                atomic(t.DATA / f, (stage / f).read_bytes())
            # Restore within one database transaction; keep leadership epochs monotonic.
            with (stage / "restore.sql").open("wb") as sql, (stage / "db.dump").open("rb") as dump:
                postgres(t, "pg_restore", "--clean", "--if-exists", "--no-owner", "--no-acl",
                         "-f", "-", stdin=dump, stdout=sql)
                sql.write(f"\nUPDATE public.cluster_state SET epoch=GREATEST(epoch,{epoch});\n".encode())
            with (stage / "restore.sql").open("rb") as sql:
                postgres(t, "psql", "-X", "-1", "-v", "ON_ERROR_STOP=1", "-U", "infer", "-d", "infer",
                         "-f", "-", stdin=sql, stdout=sp.DEVNULL)
        except BaseException:
            for f, content in previous.items():
                atomic(t.DATA / f, content)
            raise
        print("Geri yükleme tamamlandı. Önceki durum:", safety)


def schedule(action):
    if action == "disable":
        run("systemctl", "--user", "disable", "--now", "theta-backup.timer")
        return
    require(ENTRY.is_file(), "Önce ./theta install çalıştırın.")
    UNITS.mkdir(parents=True, exist_ok=True)
    atomic(UNITS / "theta-backup.service", b"""[Unit]
Description=Theta daily backup
After=theta.service
[Service]
Type=oneshot
UMask=0077
ExecStart=%h/.local/bin/theta backup
""")
    enable("theta-backup.timer", """[Unit]
Description=Theta daily backup
[Timer]
OnCalendar=*-*-* 03:00:00
Persistent=true
[Install]
WantedBy=timers.target
""", True)


def dispatch(t, args):
    if args.command == "doctor":
        return doctor(t, args)
    if args.command == "service":
        return service(args)
    if args.command == "backup" and args.action != "now":
        return schedule(args.action)
    folder = BASE if args.command in ("install", "update") else t.DATA
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (folder / ".theta.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "backup":
            backup(t)
        elif args.command == "restore":
            restore(t, args)
        else:
            deploy(t, args)
