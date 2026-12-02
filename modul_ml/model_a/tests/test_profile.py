from model_a.preprocess.profile import assess_profile


def test_missing_profile_is_treated_as_srgb():
    """Plik JPEG bez profilu barwnego jest mierzony krzywą sRGB."""
    verdict = assess_profile(icc=None, has_srgb_chunk=False, gamma=None, file_format="jpeg")
    assert verdict.allowed
    assert verdict.linearization == "srgb"


def test_gamma_one_refuses():
    """Gamma równa jeden oznacza obraz już liniowy i kończy się odmową pomiaru."""
    verdict = assess_profile(icc=None, has_srgb_chunk=False, gamma=1.0, file_format="png")
    assert not verdict.allowed
    assert verdict.name == "liniowy"


def test_display_p3_passes():
    """Profil o nazwie Display P3 jest dopuszczony i podpisany jako display_p3."""
    name = "Display P3".encode("utf-16-be")
    record = b"enUS" + len(name).to_bytes(4, "big") + (28).to_bytes(4, "big")
    payload = b"mluc" + b"\x00" * 4 + (1).to_bytes(4, "big") + (12).to_bytes(4, "big") + record + name
    assert len(b"mluc" + b"\x00" * 4 + (1).to_bytes(4, "big") + (12).to_bytes(4, "big") + record) == 28
    icc = bytearray(128 + 4 + 12 + len(payload))
    icc[128:132] = (1).to_bytes(4, "big")
    icc[132:136] = b"desc"
    icc[136:140] = (128 + 4 + 12).to_bytes(4, "big")
    icc[140:144] = len(payload).to_bytes(4, "big")
    start = 128 + 4 + 12
    icc[start : start + len(payload)] = payload
    verdict = assess_profile(icc=bytes(icc), has_srgb_chunk=False, gamma=None, file_format="jpeg")
    assert verdict.allowed
    assert verdict.name == "display_p3"


def test_heif_without_profile_is_treated_as_srgb():
    """Plik HEIF bez profilu jest mierzony jak sRGB i podpisany jako brak profilu."""
    verdict = assess_profile(icc=None, has_srgb_chunk=False, gamma=None, file_format="heif")
    assert verdict.allowed
    assert verdict.name == "brak"
    assert verdict.linearization == "srgb"


def test_apple_wide_color_sharing_profile_is_display_p3():
    """Profil Apple Wide Color Sharing jest traktowany jak Display P3."""
    name = "Apple Wide Color Sharing Profile".encode("utf-16-be")
    record = b"enUS" + len(name).to_bytes(4, "big") + (28).to_bytes(4, "big")
    payload = b"mluc" + b"\x00" * 4 + (1).to_bytes(4, "big") + (12).to_bytes(4, "big") + record + name
    icc = bytearray(128 + 4 + 12 + len(payload))
    icc[128:132] = (1).to_bytes(4, "big")
    icc[132:136] = b"desc"
    icc[136:140] = (128 + 4 + 12).to_bytes(4, "big")
    icc[140:144] = len(payload).to_bytes(4, "big")
    start = 128 + 4 + 12
    icc[start : start + len(payload)] = payload
    verdict = assess_profile(icc=bytes(icc), has_srgb_chunk=False, gamma=None, file_format="heif")
    assert verdict.allowed
    assert verdict.name == "display_p3"


def test_foreign_profile_refuses():
    """Obcy profil, tutaj Adobe RGB, nie jest mierzony."""
    name = b"Adobe RGB\x00"
    payload = b"desc" + b"\x00" * 4 + len(name).to_bytes(4, "big") + name
    icc = bytearray(128 + 4 + 12 + len(payload))
    icc[128:132] = (1).to_bytes(4, "big")
    icc[132:136] = b"desc"
    icc[136:140] = (128 + 4 + 12).to_bytes(4, "big")
    icc[140:144] = len(payload).to_bytes(4, "big")
    start = 128 + 4 + 12
    icc[start : start + len(payload)] = payload
    verdict = assess_profile(icc=bytes(icc), has_srgb_chunk=False, gamma=None, file_format="jpeg")
    assert not verdict.allowed
