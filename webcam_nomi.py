"""Names of the webcams in the order OpenCV numbers them with CAP_DSHOW (the DirectShow list of video
inputs). Windows can change that order from one day to the next (an iPhone with Camo, a virtual
camera): the app remembers its webcams by name and finds their number again each time.
Plain ctypes, no extra package. On other systems, or if anything fails, the list is empty."""
import ctypes
import sys
from ctypes import POINTER, byref, c_void_p, c_wchar_p, c_ulong, c_long

_CLSID_SYSTEM_DEVICE_ENUM = "{62BE5D10-60EB-11d0-BD3B-00A0C911CE86}"
_IID_ICREATE_DEV_ENUM = "{29840822-5B84-11D0-BD3B-00A0C911CE86}"
_CLSID_VIDEO_INPUT_CATEGORY = "{860BB310-5D01-11d0-BD3B-00A0C911CE86}"
_IID_IPROPERTY_BAG = "{55272A00-42CB-11CE-8135-00AA004BB851}"
_VT_BSTR = 8


class _GUID(ctypes.Structure):
    _fields_ = [("d1", ctypes.c_uint32), ("d2", ctypes.c_uint16), ("d3", ctypes.c_uint16),
                ("d4", ctypes.c_ubyte * 8)]


def _guid(text):
    g = _GUID()
    ctypes.oledll.ole32.CLSIDFromString(c_wchar_p(text), byref(g))
    return g


def _call(obj, index, *args, argtypes=()):
    """Calls method number `index` of the COM interface `obj`; returns the HRESULT."""
    vtbl = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
    fn = ctypes.WINFUNCTYPE(c_long, c_void_p, *argtypes)(vtbl[index])
    return fn(obj, *args)


def _release(obj):
    if obj:
        _call(obj, 2)


def webcam_names():
    """['Logitech BRIO', 'Camo', ...] in OpenCV's DirectShow order, or [] when they cannot be read."""
    if sys.platform != "win32":
        return []
    ole32 = ctypes.windll.ole32
    hr_init = ole32.CoInitializeEx(None, 0x2)          # apartment; already initialised is fine too
    names = []
    dev_enum, enum, = c_void_p(), c_void_p()
    try:
        clsid, iid = _guid(_CLSID_SYSTEM_DEVICE_ENUM), _guid(_IID_ICREATE_DEV_ENUM)
        if ole32.CoCreateInstance(byref(clsid), None, 1, byref(iid), byref(dev_enum)) != 0:
            return []
        cat = _guid(_CLSID_VIDEO_INPUT_CATEGORY)
        hr = _call(dev_enum, 3, byref(cat), byref(enum), 0, argtypes=(c_void_p, c_void_p, c_ulong))
        if hr != 0 or not enum:                          # S_FALSE: no webcam at all
            return []
        bag_iid = _guid(_IID_IPROPERTY_BAG)
        while True:
            mon, got = c_void_p(), c_ulong()
            if _call(enum, 3, 1, byref(mon), byref(got), argtypes=(c_ulong, c_void_p, c_void_p)) != 0 \
                    or got.value == 0:
                break
            bag, name = c_void_p(), ""
            try:
                if _call(mon, 9, None, None, byref(bag_iid), byref(bag),
                         argtypes=(c_void_p, c_void_p, c_void_p, c_void_p)) == 0:
                    var = (ctypes.c_ubyte * 24)()               # VARIANT
                    if _call(bag, 3, c_wchar_p("FriendlyName"), byref(var), None,
                             argtypes=(c_wchar_p, c_void_p, c_void_p)) == 0:
                        if int.from_bytes(bytes(var[0:2]), "little") == _VT_BSTR:
                            ptr = c_void_p.from_buffer(var, 8).value
                            name = ctypes.wstring_at(ptr) if ptr else ""
                        ctypes.windll.oleaut32.VariantClear(byref(var))
            finally:
                _release(bag)
                _release(mon)
            names.append(name)
    except Exception:  # noqa: BLE001 - without names the app falls back to the numbers
        return []
    finally:
        _release(enum)
        _release(dev_enum)
        if hr_init in (0, 1):
            ole32.CoUninitialize()
    return names


def find(names, name, index):
    """Number of the webcam called `name` today, or the old number when the name is unknown."""
    if name and name in names:
        return names.index(name)
    return index


if __name__ == "__main__":
    for i, n in enumerate(webcam_names()):
        print(i, n)
