ALIASES = {
    "epoch": ["epoch", "date", "datetime", "time"],
    "x": ["x", "x_m", "position_x", "pos_x"],
    "y": ["y", "y_m", "position_y", "pos_y"],
    "z": ["z", "z_m", "position_z", "pos_z"],
    "vx": ["vx", "vx_m_s", "velocity_x"],
    "vy": ["vy", "vy_m_s", "velocity_y"],
    "vz": ["vz", "vz_m_s", "velocity_z"],
}


def normalize_column_names(data: dict) -> dict:
    """
    Normalize common orbital data column names.
    Does not automatically convert units.
    """

    result = {}

    lower_data = {str(key).strip().lower(): value for key, value in data.items()}

    for standard_name, possible_names in ALIASES.items():
        for alias in possible_names:
            if alias in lower_data:
                result[standard_name] = lower_data[alias]
                break

    return result
