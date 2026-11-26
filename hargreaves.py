import numpy as np

def compute_et0_cm(dates, t_mean, t_max, t_min, lat_deg=15.7161):
    """Hargreaves-Samani reference evapotranspiration in cm/day."""
    lat_rad = np.radians(lat_deg)
    doy = dates.dayofyear.to_numpy()
    
    # Extraterrestrial radiation Ra (MJ m^-2 day^-1)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365.0)
    delta = 0.409 * np.sin(2 * np.pi * doy / 365.0 - 1.39)
    ws = np.arccos(-np.tan(lat_rad) * np.tan(delta))
    ra = (24 * 60 / np.pi) * 0.0820 * dr * (
        ws * np.sin(lat_rad) * np.sin(delta) + np.cos(lat_rad) * np.cos(delta) * np.sin(ws)
    )
    
    # Hargreaves equation (mm/day -> divide by 10 for cm/day)
    temp_range = np.maximum(t_max - t_min, 0.0)
    et0_mm = 0.0023 * (0.408 * ra) * (t_mean + 17.8) * np.sqrt(temp_range)
    return et0_mm / 10.0
