"""Bind benchmark observation callbacks. Used by the native R1 executor."""


def install_visual_evidence(session, controller):
    adapter = getattr(session, "scene_adapter", None)
    install = getattr(adapter, "install_visual_evidence", None)
    return install(session, controller) if install else None
