"""Regenerate checked-in PTX with libnvrtc.so.12 (12.4.127)."""
import ctypes as c
from pathlib import Path

src = Path(__file__).parent / "src/project.cu"
lib = c.CDLL("libnvrtc.so.12")
program = c.c_void_p()


def check(code):
    if code:
        raise RuntimeError(f"NVRTC error {code}")


def read(kind):
    size = c.c_size_t()
    check(getattr(lib, "nvrtcGet" + kind + "Size")(program, c.byref(size)))
    data = c.create_string_buffer(size.value)
    check(getattr(lib, "nvrtcGet" + kind)(program, data))
    return data.value.decode()


check(lib.nvrtcCreateProgram(c.byref(program), src.read_bytes(), b"project.cu", 0, None, None))
try:
    options = (c.c_char_p*2)(b"--gpu-architecture=compute_52", b"--fmad=false")
    status = lib.nvrtcCompileProgram(program, len(options), options)
    if status:
        print(read("ProgramLog"))
    check(status)
    text = read("PTX")
    src.with_suffix(".ptx").write_text("\n".join(line.rstrip() for line in text.strip().splitlines())+"\n")
finally:
    check(lib.nvrtcDestroyProgram(c.byref(program)))
