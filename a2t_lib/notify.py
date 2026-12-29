"""Уведомление Windows и звук по окончании долгого прогона."""

from __future__ import annotations

import base64
import os
import subprocess
import sys
from xml.sax.saxutils import escape

# Короткие прогоны пользователь и так видит; уведомляем, если он мог отойти.
LONG_RUN_SECONDS = 60.0

# AUMID PowerShell зарегистрирован в каждой Windows 10/11, без него тост не показывается.
_POWERSHELL_AUMID = r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"

# XML передаётся через переменную окружения, поэтому текст не попадает в код скрипта.
_WINRT = "ContentType = WindowsRuntime] > $null"
_TOAST_SCRIPT = f"""
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, {_WINRT}
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, {_WINRT}
$xml = New-Object Windows.Data.Xml.Dom.XmlDocument
$xml.LoadXml($env:A2T_TOAST_XML)
$toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{_POWERSHELL_AUMID}').Show($toast)
"""


def should_notify(elapsed_seconds: float, threshold: float = LONG_RUN_SECONDS) -> bool:
    return elapsed_seconds >= threshold


def toast_xml(title: str, message: str) -> str:
    return (
        '<toast><visual><binding template="ToastGeneric">'
        f"<text>{escape(title)}</text><text>{escape(message)}</text>"
        '</binding></visual><audio silent="true"/></toast>'
    )


def _play_sound(success: bool) -> None:
    try:
        import winsound

        sound = winsound.MB_OK if success else winsound.MB_ICONHAND
        winsound.MessageBeep(sound)
    except Exception:
        pass


def notify_finished(title: str, message: str, *, success: bool = True) -> None:
    """Показывает тост и проигрывает системный звук; на других ОС ничего не делает."""
    if sys.platform != "win32":
        return
    _play_sound(success)
    encoded = base64.b64encode(_TOAST_SCRIPT.encode("utf-16-le")).decode("ascii")
    env = dict(os.environ, A2T_TOAST_XML=toast_xml(title, message))
    try:
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError:
        pass
