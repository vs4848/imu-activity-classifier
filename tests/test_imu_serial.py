from imu_serial import parse_line


def test_parse_valid_line():
    row = parse_line("12345,0.1234,-0.5678,9.8100,0.0012,-0.0034,0.0005")
    assert row == {
        "millis": 12345,
        "ax": 0.1234, "ay": -0.5678, "az": 9.81,
        "gx": 0.0012, "gy": -0.0034, "gz": 0.0005,
    }


def test_parse_rejects_wrong_field_count():
    assert parse_line("123,1.0,2.0") is None


def test_parse_rejects_non_numeric():
    assert parse_line("ERR,MPU6050 not found - check wiring") is None


def test_parse_rejects_empty_and_whitespace():
    assert parse_line("") is None
    assert parse_line("   \r\n") is None


def test_parse_strips_whitespace():
    row = parse_line("1,0,0,9.81,0,0,0\r\n")
    assert row is not None
    assert row["millis"] == 1
