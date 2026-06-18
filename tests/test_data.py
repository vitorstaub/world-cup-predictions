from worldcup.data import canonical_name


def test_known_aliases_map_to_canonical_names():
    assert canonical_name("USA") == "United States"
    assert canonical_name("Korea Republic") == "South Korea"


def test_unknown_name_is_trimmed():
    assert canonical_name("  Brazil ") == "Brazil"
