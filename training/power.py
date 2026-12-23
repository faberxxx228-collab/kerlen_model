import ctypes as ct
from ctypes import wintypes as w
import time,threading,subprocess
api=ct.WinDLL("kernel32",use_last_error=True)
user=ct.WinDLL("user32",use_last_error=True)
class Last(ct.Structure):
    _fields_=[("size",w.UINT),("tick",w.DWORD)]

def active():
    n=ct.c_ulonglong()
    if not api.QueryUnbiasedInterruptTime(ct.byref(n)):raise ct.WinError(ct.get_last_error())
    return n.value/10000000

def last_input():
    v=Last()
    v.size=ct.sizeof(v)
    if not user.GetLastInputInfo(ct.byref(v)):raise ct.WinError(ct.get_last_error())
    return v.tick

def idle():
    return ((api.GetTickCount()-last_input()) & 0xffffffff)/1000

def locked():
    user.OpenInputDesktop.restype=w.HANDLE
    user.CloseDesktop.argtypes=[w.HANDLE]
    user.SwitchDesktop.argtypes=[w.HANDLE]
    h=user.OpenInputDesktop(0,False,0x100)
    if not h:return True
    try:return not bool(user.SwitchDesktop(h))
    finally:user.CloseDesktop(h)

class Night:
    def __init__(self):
        self.stamp=None
        self.stop=threading.Event()
    def dark(self):
        while not self.stop.wait(2):
            if idle()<90:continue
            stamp=last_input()
            if not locked() and not user.LockWorkStation():continue
            if self.stop.wait(3) or last_input()!=stamp:continue
            if not locked():continue
            user.PostMessageW(0xffff,0x112,0xf170,2)
            self.stamp=stamp
            return
    def begin(self):
        threading.Thread(target=self.dark,daemon=True).start()
    def finish(self):
        self.stop.set()
        if self.stamp is None or self.stamp!=last_input() or not locked():return
        cmd="Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.Application]::SetSuspendState([System.Windows.Forms.PowerState]::Suspend,$false,$false)"
        subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",cmd],creationflags=subprocess.CREATE_NO_WINDOW)
