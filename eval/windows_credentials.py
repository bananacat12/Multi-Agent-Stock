"""Read and set the pilot's DeepSeek key in Windows Credential Manager."""

import argparse
import ctypes
from ctypes import wintypes
import getpass
import os
import sys
import warnings

TARGET = "Stock Analysis Desk/DeepSeek API"
CRED_TYPE_GENERIC = 1
CRED_PERSIST_LOCAL_MACHINE = 2
ERROR_NOT_FOUND = 1168
MAX_BLOB_BYTES = 2560


class Credential(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR),
        ("LastWritten", wintypes.FILETIME),
        ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


def _api():
    api = ctypes.WinDLL("Advapi32.dll", use_last_error=True)
    credential_ptr = ctypes.POINTER(Credential)
    api.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(credential_ptr)]
    api.CredReadW.restype = wintypes.BOOL
    api.CredWriteW.argtypes = [credential_ptr, wintypes.DWORD]
    api.CredWriteW.restype = wintypes.BOOL
    api.CredFree.argtypes = [ctypes.c_void_p]
    api.CredFree.restype = None
    return api


def read_deepseek_key():
    if os.name != "nt":
        return None
    api = _api()
    ptr = ctypes.POINTER(Credential)()
    if not api.CredReadW(TARGET, CRED_TYPE_GENERIC, 0, ctypes.byref(ptr)):
        code = ctypes.get_last_error()
        if code == ERROR_NOT_FOUND:
            return None
        raise ctypes.WinError(code)
    try:
        value = ptr.contents
        if not 0 < value.CredentialBlobSize <= MAX_BLOB_BYTES:
            raise ValueError("Stored DeepSeek credential has an invalid size")
        return ctypes.string_at(value.CredentialBlob, value.CredentialBlobSize).decode("utf-8")
    finally:
        api.CredFree(ptr)


def save_deepseek_key(key):
    if os.name != "nt":
        raise RuntimeError("Windows Credential Manager is only available on Windows")
    encoded = key.strip().encode("utf-8")
    if not 0 < len(encoded) <= MAX_BLOB_BYTES:
        raise ValueError("A non-empty API key is required")
    blob = (ctypes.c_ubyte * len(encoded)).from_buffer_copy(encoded)
    credential = Credential()
    credential.Type = CRED_TYPE_GENERIC
    credential.TargetName = TARGET
    credential.CredentialBlobSize = len(blob)
    credential.CredentialBlob = ctypes.cast(blob, ctypes.POINTER(ctypes.c_ubyte))
    credential.Persist = CRED_PERSIST_LOCAL_MACHINE
    credential.UserName = "DeepSeek API"
    try:
        if not _api().CredWriteW(ctypes.byref(credential), 0):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        ctypes.memset(blob, 0, len(blob))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("save", "status"))
    args = parser.parse_args(argv)
    if args.action == "status":
        present = read_deepseek_key() is not None
        print(f"{TARGET}: {'saved' if present else 'not found'}")
        return int(not present)
    if not sys.stdin.isatty():
        parser.error("Use an interactive terminal for hidden entry")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            key = getpass.getpass("DeepSeek API key (hidden; Enter without key to cancel): ").strip()
    except (getpass.GetPassWarning, EOFError, KeyboardInterrupt):
        print("Cancelled.")
        return 2
    if not key:
        print("Cancelled.")
        return 2
    save_deepseek_key(key)
    if read_deepseek_key() != key:
        raise RuntimeError("Credential readback did not match")
    print(f"Saved and verified in Windows Credential Manager: {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
